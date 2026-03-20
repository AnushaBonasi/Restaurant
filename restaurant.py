import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from textblob import TextBlob

# --- Page Configuration ---
st.set_page_config(
    page_title="Universal Restaurant Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. Universal Column Mapping Configuration ---
# This helps the code understand different CSV formats automatically
COLUMN_MAPPINGS = {
    'restaurant_name': ['restaurant name', 'name', 'title', 'restaurant'],
    'city': ['city', 'location', 'town', 'area'],
    'cuisine': ['cuisine', 'cuisines', 'food type', 'category'],
    'rating': ['rating', 'rate', 'aggregate rating', 'stars'],
    'votes': ['votes', 'review count', 'number of reviews'],
    'cost_for_two': ['cost for two', 'price', 'approx cost(for two people)', 'average cost for two'],
    'url': ['google maps url', 'url', 'link', 'map link'],
    'online_delivery': ['online delivery', 'has online delivery', 'delivery'],
    'table_booking': ['table booking', 'has table booking', 'reservation']
}


# --- 2. Helper Functions ---

def get_city_coordinates():
    """Dictionary of major Indian cities for map fallback"""
    return {
        'Bangalore': (12.9716, 77.5946), 'Mumbai': (19.0760, 72.8777),
        'Delhi': (28.7041, 77.1025), 'Chennai': (13.0827, 80.2707),
        'Hyderabad': (17.3850, 78.4867), 'Kolkata': (22.5726, 88.3639),
        'Pune': (18.5204, 73.8567), 'Vijayawada': (16.5062, 80.6480),
        'Visakhapatnam': (17.6868, 83.2185), 'Tirupati': (13.6288, 79.4192),
        'Jaipur': (26.9124, 75.7873)
    }


def find_column(df, target_key):
    """Finds the correct column name in the dataframe regardless of naming convention"""
    # Clean all column names: lowercase, strip spaces
    df_cols_clean = {col.lower().strip(): col for col in df.columns}

    possible_names = COLUMN_MAPPINGS.get(target_key, [])

    for name in possible_names:
        if name in df_cols_clean:
            return df_cols_clean[name]  # Return the original column name

    return None


def load_and_standardize_data(uploaded_file):
    if uploaded_file is None:
        return pd.DataFrame()

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        return pd.DataFrame()

    # --- Standardize Columns ---
    # Create a mapping of found columns to standard internal names
    rename_dict = {}

    # Map core columns
    for standard_name in ['restaurant_name', 'city', 'cuisine', 'rating', 'votes', 'cost_for_two', 'url',
                          'online_delivery', 'table_booking']:
        found_col = find_column(df, standard_name)
        if found_col:
            rename_dict[found_col] = standard_name

    df = df.rename(columns=rename_dict)

    # --- Data Cleaning ---
    # Clean numeric fields
    if 'rating' in df.columns:
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3.5)
    else:
        df['rating'] = 3.5  # Default if missing

    if 'cost_for_two' in df.columns:
        # Remove commas if present
        df['cost_for_two'] = df['cost_for_two'].astype(str).str.replace(',', '')
        df['cost_for_two'] = pd.to_numeric(df['cost_for_two'], errors='coerce').fillna(500)
    else:
        df['cost_for_two'] = 500

    if 'votes' in df.columns:
        df['votes'] = pd.to_numeric(df['votes'], errors='coerce').fillna(0)
    else:
        df['votes'] = 0

    # Clean string fields
    if 'city' not in df.columns: df['city'] = 'Unknown'
    if 'cuisine' not in df.columns: df['cuisine'] = 'Various'
    if 'restaurant_name' not in df.columns: df['restaurant_name'] = 'Unknown Restaurant'

    # --- Create Missing Geography Data ---
    # If Lat/Long missing, generate based on City
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        city_coords = get_city_coordinates()
        # Map city to coords, default to center of India
        df['latitude'] = df['city'].map(lambda x: city_coords.get(str(x).strip().title(), (20.5937, 78.9629))[0])
        df['longitude'] = df['city'].map(lambda x: city_coords.get(str(x).strip().title(), (20.5937, 78.9629))[1])
        # Add jitter to prevent overlap
        df['latitude'] = df['latitude'] + np.random.uniform(-0.03, 0.03, len(df))
        df['longitude'] = df['longitude'] + np.random.uniform(-0.03, 0.03, len(df))

    # --- Create Sentiment based on Rating (if reviews missing) ---
    if 'rating' in df.columns:
        def get_sentiment(r):
            if r >= 4.0:
                return "Positive"
            elif r <= 2.5:
                return "Negative"
            else:
                return "Neutral"

        df['sentiment'] = df['rating'].apply(get_sentiment)

    return df


# --- 3. Main Application ---

st.sidebar.title(":fork_and_knife: Restaurant Analytics")
uploaded_file = st.sidebar.file_uploader("Upload CSV (Any Format)", type=["csv"])

# Load Data
df = load_and_standardize_data(uploaded_file)

if df.empty:
    st.title("📊 Universal Restaurant Dashboard")
    st.info("Upload any restaurant CSV file to begin analysis. The app will automatically detect columns.")
    st.stop()

# --- Sidebar Filters ---
st.sidebar.header("Filters")

# Search
search_query = st.sidebar.text_input("Search Name")

# City Filter
cities = ['All'] + sorted(df['city'].unique().tolist())
selected_city = st.sidebar.selectbox("Select City", cities)

# Cuisine Filter
all_cuisines = set()
for c in df['cuisine'].dropna():
    all_cuisines.update([x.strip() for x in str(c).split(',')])
cuisines_list = ['All'] + sorted(list(all_cuisines))
selected_cuisine = st.sidebar.selectbox("Select Cuisine", cuisines_list)

# Rating Slider
rating_range = st.sidebar.slider("Rating Range", 0.0, 5.0, (0.0, 5.0))

# Price Range
min_price = int(df['cost_for_two'].min())
max_price = int(df['cost_for_two'].max())
price_range = st.sidebar.slider("Price Range (For Two)", min_price, max_price, (min_price, max_price))

# Boolean Filters
online_delivery = st.sidebar.checkbox("Online Delivery Only")
table_booking = st.sidebar.checkbox("Table Booking Only")

# --- Apply Filters ---
df_filtered = df.copy()

if search_query:
    df_filtered = df_filtered[df_filtered['restaurant_name'].str.contains(search_query, case=False, na=False)]

if selected_city != 'All':
    df_filtered = df_filtered[df_filtered['city'] == selected_city]

if selected_cuisine != 'All':
    df_filtered = df_filtered[df_filtered['cuisine'].str.contains(selected_cuisine, case=False, na=False)]

df_filtered = df_filtered[
    (df_filtered['rating'] >= rating_range[0]) & (df_filtered['rating'] <= rating_range[1]) &
    (df_filtered['cost_for_two'] >= price_range[0]) & (df_filtered['cost_for_two'] <= price_range[1])
    ]

if online_delivery and 'online_delivery' in df_filtered.columns:
    df_filtered = df_filtered[df_filtered['online_delivery'].astype(str).str.lower().str.contains('yes')]
if table_booking and 'table_booking' in df_filtered.columns:
    df_filtered = df_filtered[df_filtered['table_booking'].astype(str).str.lower().str.contains('yes')]

# --- Main Dashboard ---
st.title("📊 Universal Restaurant Analytics Dashboard")

# KPIs
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1: st.metric("Total Restaurants", f"{len(df_filtered):,}")
with kpi2: st.metric("Average Rating", f"{df_filtered['rating'].mean():.2f}")
with kpi3: st.metric("Top Cuisine", df_filtered['cuisine'].mode()[0] if not df_filtered.empty else "N/A")
with kpi4: st.metric("Avg Cost (Two)", f"₹{df_filtered['cost_for_two'].mean():.0f}")

st.markdown("---")

# --- Visualizations ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Restaurants by City (Clickable)")
    if not df_filtered.empty:
        city_counts = df_filtered['city'].value_counts().reset_index()
        city_counts.columns = ['City', 'Count']

        # Create figure with selection capability
        fig_city = px.bar(city_counts, x='City', y='Count', color='Count')
        fig_city.update_traces(marker_color='#3366CC')

        # Display chart and capture click events
        st.plotly_chart(fig_city, use_container_width=True, key="city_chart")

        # Handle Click Event
        # Note: Plotly's native click-to-navigate in Streamlit requires this trick
        # We check if the user clicked a point in the chart
        selected_points = st.session_state.get("city_chart", {}).get('selection', {}).get('point_indices', [])
        if selected_points:
            clicked_city = city_counts.iloc[selected_points[0]]['City']
            st.info(f"Clicked: **{clicked_city}**. Scrolling to map...")
            # Update sidebar filter to reflect click
            st.session_state['selected_city_map'] = clicked_city
    else:
        st.info("No data for city chart.")

with col2:
    st.subheader("Cuisine Popularity")
    cuisine_series = df_filtered['cuisine'].str.split(',').explode().str.strip()
    cuisine_counts = cuisine_series.value_counts().reset_index().head(10)
    cuisine_counts.columns = ['Cuisine', 'Count']
    st.plotly_chart(px.pie(cuisine_counts, values='Count', names='Cuisine', hole=0.4), use_container_width=True)

# --- Top 10 Table ---
st.subheader("Top 10 Highest Rated Restaurants")
top_10 = df_filtered.sort_values(by=['rating', 'votes'], ascending=[False, False]).head(10)
st.dataframe(top_10[['restaurant_name', 'city', 'cuisine', 'rating', 'cost_for_two']], use_container_width=True)

# --- Sentiment Analysis ---
st.subheader("Sentiment Analysis (Derived from Ratings)")
sentiment_counts = df_filtered['sentiment'].value_counts().reset_index()
sentiment_counts.columns = ['Sentiment', 'Count']
fig_sent = px.bar(sentiment_counts, x='Sentiment', y='Count', color='Sentiment',
                  color_discrete_map={'Positive': 'green', 'Negative': 'red', 'Neutral': 'gray'})
st.plotly_chart(fig_sent, use_container_width=True)

# --- Geo Visualization ---
st.subheader("Restaurant Location Map")

# Check if a city was clicked in the chart above
map_center = [df_filtered['latitude'].mean(), df_filtered['longitude'].mean()]
map_zoom = 4

# Logic to handle "Click City -> Navigate to Map"
if 'selected_city_map' in st.session_state:
    clicked_city_name = st.session_state['selected_city_map']
    # Filter map data for that specific city
    map_data = df_filtered[df_filtered['city'] == clicked_city_name]

    if not map_data.empty:
        # Zoom in on the specific city
        map_center = [map_data['latitude'].mean(), map_data['longitude'].mean()]
        map_zoom = 12
        st.markdown(f"**Showing results for: {clicked_city_name}**")
    else:
        map_data = df_filtered  # Fallback
else:
    map_data = df_filtered

# Generate Map
if not map_data.empty:
    m = folium.Map(location=map_center, zoom_start=map_zoom)

    for idx, row in map_data.iterrows():
        # Get URL if available
        map_url = row.get('url', '')
        popup_html = f"<b>{row['restaurant_name']}</b><br>Rating: {row['rating']}<br>"

        # Add Link Button to popup if URL exists
        if pd.notnull(map_url) and map_url != '':
            popup_html += f'<a href="{map_url}" target="_blank" class="btn btn-primary" style="color:white;background-color:#337ab7;padding:5px;border-radius:3px;text-decoration:none;">Open in Google Maps</a>'

        folium.Marker(
            location=[row['latitude'], row['longitude']],
            popup=folium.Popup(popup_html, max_width=300),
            icon=folium.Icon(color='blue', icon='cutlery', prefix='fa')
        ).add_to(m)

    st_data = st_folium(m, width=725, height=450)
else:
    st.warning("No location data available to display on map.")