import streamlit as st
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import requests
import time

# --- CONSTANTS ---
OSRM_BASE_URL = "http://router.project-osrm.org/route/v1/driving/"
EARTH_RADIUS_KM = 6371.0

# --- CORE LOGIC ---

@st.cache_data
def load_data(file):
    """Loads location data from an Excel file."""
    df = pd.read_excel(file)
    # Ensure columns match expected or handle variations
    if 'Location Name' not in df.columns:
        # try to guess or use index
        df['Location Name'] = df.iloc[:, 0]
    
    # We need Latitude and Longitude
    # Find columns that look like lat/lon
    lat_col = next((col for col in df.columns if 'lat' in str(col).lower()), None)
    lon_col = next((col for col in df.columns if 'lon' in str(col).lower() or 'lng' in str(col).lower()), None)
    
    if lat_col and lon_col:
        df = df.rename(columns={lat_col: 'Latitude', lon_col: 'Longitude'})
    else:
        # Assume columns 1 and 2 if 0 is name
        df = df.rename(columns={df.columns[1]: 'Latitude', df.columns[2]: 'Longitude'})
        
    return df

def latlon_to_cartesian(lat, lon):
    """Convert lat/lon to 3D cartesian coordinates for KDTree."""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    x = EARTH_RADIUS_KM * np.cos(lat_rad) * np.cos(lon_rad)
    y = EARTH_RADIUS_KM * np.cos(lat_rad) * np.sin(lon_rad)
    z = EARTH_RADIUS_KM * np.sin(lat_rad)
    return x, y, z

def build_spatial_index(df):
    """Builds a cKDTree for fast spatial queries."""
    coords = np.column_stack(latlon_to_cartesian(df['Latitude'].values, df['Longitude'].values))
    tree = cKDTree(coords)
    return tree

def get_top_k_aerial_neighbors(tree, target_lat, target_lon, df, k=5):
    """Returns the top K closest neighbors based on aerial distance."""
    # Convert target to cartesian
    target_cart = latlon_to_cartesian(target_lat, target_lon)
    
    # Query tree (k+1 to exclude the point itself if it's in the tree)
    distances, indices = tree.query(target_cart, k=k+1)
    
    # Filter out if distance is exactly 0 (it's the same point)
    neighbors = []
    for dist, idx in zip(distances, indices):
        if dist > 0.001:  # more than 1 meter
            row = df.iloc[idx]
            neighbors.append({
                'Name': row['Location Name'],
                'Latitude': row['Latitude'],
                'Longitude': row['Longitude'],
                'Aerial_Distance_km': dist
            })
            if len(neighbors) == k:
                break
    return neighbors

def get_osrm_route(start_lat, start_lon, end_lat, end_lon):
    """Fetches road distance and route geometry from OSRM."""
    # OSRM expects lon,lat format
    coords_str = f"{start_lon},{start_lat};{end_lon},{end_lat}"
    url = f"{OSRM_BASE_URL}{coords_str}?overview=full&geometries=geojson"
    
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        
        if data['code'] == 'Ok':
            route = data['routes'][0]
            distance_km = route['distance'] / 1000.0  # OSRM returns meters
            duration_min = route['duration'] / 60.0   # OSRM returns seconds
            geometry = route['geometry']              # GeoJSON LineString
            return {
                'distance_km': distance_km,
                'duration_min': duration_min,
                'geometry': geometry
            }
    except Exception as e:
        print(f"OSRM Error: {e}")
        return None
    
    return None

def get_top_road_neighbors(start_lat, start_lon, aerial_neighbors, top_n=3):
    """Calculates road distance for a shortlist and returns the top N."""
    results = []
    for idx, neighbor in enumerate(aerial_neighbors):
        route_info = get_osrm_route(start_lat, start_lon, neighbor['Latitude'], neighbor['Longitude'])
        if route_info:
            results.append({
                'Name': neighbor['Name'],
                'Latitude': neighbor['Latitude'],
                'Longitude': neighbor['Longitude'],
                'Aerial_Distance_km': neighbor['Aerial_Distance_km'],
                'Road_Distance_km': route_info['distance_km'],
                'Duration_min': route_info['duration_min'],
                'Geometry': route_info['geometry']
            })
        
        # Add slight delay for public API
        if idx < len(aerial_neighbors) - 1:
            time.sleep(0.1)
            
    # Sort by road distance
    results.sort(key=lambda x: x['Road_Distance_km'])
    
    return results[:top_n]

def run_batch_export(df, tree, top_k):
    import io
    progress_text = "Operation in progress. Please wait."
    my_bar = st.progress(0, text=progress_text)
    
    output_data = []
    total = len(df)
    
    for i in range(total):
        row = df.iloc[i]
        start_lat = row['Latitude']
        start_lon = row['Longitude']
        name = row['Location Name']
        
        aerial_neighbors = get_top_k_aerial_neighbors(tree, start_lat, start_lon, df, k=max(top_k, 5))
        road_neighbors = get_top_road_neighbors(start_lat, start_lon, aerial_neighbors, top_n=top_k)
        
        for rank, neighbor in enumerate(road_neighbors, start=1):
            output_data.append({
                'Source Site': name,
                'Source Lat': start_lat,
                'Source Lon': start_lon,
                'Rank': rank,
                'Neighbor Name': neighbor['Name'],
                'Neighbor Lat': neighbor['Latitude'],
                'Neighbor Lon': neighbor['Longitude'],
                'Aerial Distance (km)': round(neighbor['Aerial_Distance_km'], 2),
                'Road Distance (km)': round(neighbor['Road_Distance_km'], 2),
                'Driving Time (min)': round(neighbor['Duration_min'], 1)
            })
            
        progress_percentage = int((i + 1) / total * 100)
        my_bar.progress(progress_percentage, text=f"Processed {i+1}/{total} locations...")
        
    my_bar.empty()
    res_df = pd.DataFrame(output_data)
    
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        res_df.to_excel(writer, index=False, sheet_name='Distances')
    
    return output.getvalue()

def main():
    st.set_page_config(layout="wide", page_title="Location Distance Dashboard")
    st.title("📍 Location Distance Dashboard")
    
    # Session state for data
    if 'baseline_df' not in st.session_state:
        st.session_state.baseline_df = None
    if 'tree' not in st.session_state:
        st.session_state.tree = None

    # Sidebar
    st.sidebar.header("1. Upload Data")
    uploaded_file = st.sidebar.file_uploader("Upload Excel with Locations", type=["xlsx"])
    
    # Initialize with default file if exists and not yet loaded
    if uploaded_file is None and st.session_state.baseline_df is None:
        import os
        default_path = r'c:\Work\distance\India_Locations_500.xlsx'
        if os.path.exists(default_path):
            with open(default_path, 'rb') as f:
                df = load_data(f)
                st.session_state.baseline_df = df
                st.session_state.tree = build_spatial_index(df)
            st.sidebar.success(f"Loaded default sample with {len(df)} locations.")
            
    if uploaded_file is not None:
        try:
            df = load_data(uploaded_file)
            st.session_state.baseline_df = df
            st.session_state.tree = build_spatial_index(df)
            st.sidebar.success(f"Loaded {len(df)} custom locations.")
        except Exception as e:
            st.sidebar.error(f"Error loading file: {e}")
            
    if st.session_state.baseline_df is not None:
        df = st.session_state.baseline_df
        tree = st.session_state.tree
        
        # Display settings
        st.sidebar.header("2. Settings")
        top_k = st.sidebar.slider("Top N Neighbors to find", min_value=1, max_value=10, value=3)
        
        # Search
        st.sidebar.header("3. Examine a Location")
        site_names = df['Location Name'].astype(str).tolist()
        selected_site = st.sidebar.selectbox("Select a site to view its closest neighbors:", site_names)
        
        # Batch Export
        st.sidebar.header("4. Batch Export")
        if st.sidebar.button("Run Global Batch Export"):
            st.session_state.run_batch = True
        else:
            if 'run_batch' not in st.session_state:
                st.session_state.run_batch = False
            
        # Main layout
        col1, col2 = st.columns([1, 2])
        
        # Action when site is selected
        if selected_site and not st.session_state.run_batch:
            row = df[df['Location Name'].astype(str) == selected_site].iloc[0]
            start_lat = row['Latitude']
            start_lon = row['Longitude']
            
            with st.spinner("Calculating Aerial Distance..."):
                aerial_neighbors = get_top_k_aerial_neighbors(tree, start_lat, start_lon, df, k=max(top_k, 5))
            
            with st.spinner("Fetching Road Distances from OSRM..."):
                road_neighbors = get_top_road_neighbors(start_lat, start_lon, aerial_neighbors, top_n=top_k)
                
            with col1:
                st.subheader(f"Closest Neighbors to {selected_site}")
                if road_neighbors:
                    res_df = pd.DataFrame(road_neighbors)
                    display_df = res_df[['Name', 'Road_Distance_km', 'Duration_min']].copy()
                    display_df['Road_Distance_km'] = display_df['Road_Distance_km'].round(2)
                    display_df['Duration_min'] = display_df['Duration_min'].round(1)
                    st.dataframe(display_df, use_container_width=True)
                else:
                    st.error("Failed to fetch road distances.")
                    
            with col2:
                import folium
                from streamlit_folium import st_folium
                
                m = folium.Map(location=[start_lat, start_lon], zoom_start=11)
                folium.Marker([start_lat, start_lon], popup=selected_site, icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
                
                colors = ['blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue', 'darkgreen', 'darkblue', 'darkpurple', 'lightgray']
                
                for idx, neighbor in enumerate(road_neighbors):
                    n_lat = neighbor['Latitude']
                    n_lon = neighbor['Longitude']
                    n_name = neighbor['Name']
                    dist = neighbor['Road_Distance_km']
                    color = colors[idx % len(colors)]
                    
                    folium.Marker([n_lat, n_lon], popup=f"{n_name} ({dist:.1f}km)", icon=folium.Icon(color=color)).add_to(m)
                    
                    # Add route polyline if geometry exists
                    geom = neighbor.get('Geometry')
                    if geom and geom['type'] == 'LineString':
                        points = [[p[1], p[0]] for p in geom['coordinates']]
                        folium.PolyLine(points, color=color, weight=4, opacity=0.7).add_to(m)
                
                st_folium(m, height=600, use_container_width=True)
                
        elif st.session_state.run_batch:
            st.subheader("Batch Export")
            st.warning("Running the batch export will calculate road distances for all locations. This uses a public API and will take time to avoid rate limits.")
            
            if st.button("Start Processing"):
                with st.spinner("Processing..."):
                    excel_data = run_batch_export(df, tree, top_k)
                    st.success("Batch processing complete!")
                    st.download_button(
                        label="Download Excel File",
                        data=excel_data,
                        file_name="Location_Distances.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                    
            if st.button("Cancel Batch Mode"):
                st.session_state.run_batch = False
                st.rerun()
                
    else:
        st.info("Please upload a baseline locations file to start.")

if __name__ == "__main__":
    main()
