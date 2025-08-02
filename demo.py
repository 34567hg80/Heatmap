import streamlit as st
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os

# --- Simulation Parameters (Inspired by ENVI-met data) ---
MATERIALS = {
    'asphalt':       {'albedo': 0.10, 'color': (48, 48, 48)},
    'concrete':      {'albedo': 0.35, 'color': (128, 128, 128)},
    'building':      {'albedo': 0.40, 'color': (139, 69, 19)},
    'vegetation':    {'albedo': 0.25, 'color': (34, 139, 34)},
    'water':         {'albedo': 0.08, 'color': (70, 130, 180)},
    'sky':           {'albedo': 1.00, 'color': (135, 206, 235)}
}
BASE_AIR_TEMP_C = 32.0
SOLAR_RADIATION_W_M2 = 900.0

def segment_image_by_color(image, n_clusters=6):
    """Segments the image into material classes using K-Means clustering."""
    img_small = image.resize((100, 100), Image.Resampling.LANCZOS)
    img_array = np.array(img_small, dtype=np.float64) / 255
    pixels = img_array.reshape((-1, 3))
    
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    kmeans.fit(pixels)
    
    original_pixels = np.array(image, dtype=np.float64) / 255
    original_pixels = original_pixels.reshape((-1, 3))
    labels = kmeans.predict(original_pixels)
    
    return labels.reshape(image.height, image.width), kmeans.cluster_centers_

def classify_materials(dominant_colors):
    """Matches cluster colors to the predefined material list."""
    material_map = {}
    for i, color in enumerate(dominant_colors):
        color_255 = color * 255
        min_dist = float('inf')
        best_material = None
        for name, properties in MATERIALS.items():
            dist = np.linalg.norm(color_255 - np.array(properties['color']))
            if dist < min_dist:
                min_dist = dist
                best_material = name
        material_map[i] = best_material
    return material_map

def generate_heatmaps_data(image: Image.Image):
    """
    Processes an image and generates temperature heatmaps data.
    Returns the original image and the temperature arrays.
    """
    # 1. Segment image
    st.info("Step 1: Segmenting image into material classes...")
    segmented_map, dominant_colors = segment_image_by_color(image)
    material_map = classify_materials(dominant_colors)
    
    albedo_map = np.zeros(segmented_map.shape)
    for label, material_name in material_map.items():
        albedo_map[segmented_map == label] = MATERIALS[material_name]['albedo']

    # 2. Simulate temperatures
    st.info("Step 2: Simulating temperatures based on material properties...")
    absorbed_radiation = SOLAR_RADIATION_W_M2 * (1 - albedo_map)
    surface_temp = BASE_AIR_TEMP_C + (absorbed_radiation * 0.045)
    
    for label, material_name in material_map.items():
        if material_name == 'vegetation':
            surface_temp[segmented_map == label] -= 6.0
        elif material_name == 'water':
            surface_temp[segmented_map == label] -= 8.0
        elif material_name == 'sky':
            surface_temp[segmented_map == label] = 10.0

    air_temp = gaussian_filter(BASE_AIR_TEMP_C + (surface_temp - BASE_AIR_TEMP_C) * 0.4, sigma=5)
    env_temp = gaussian_filter(surface_temp, sigma=20)
    
    return image, surface_temp, air_temp, env_temp

# --- Streamlit Application ---
st.set_page_config(page_title="Image to Heatmap Generator", layout="wide")
st.title("Image to Urban Heatmap Generator")

st.markdown("""
This application takes an image as input, segments it into different material types
(e.g., asphalt, concrete, vegetation), and then simulates and visualizes
Surface, Air, and Environment Temperatures based on ENVI-met inspired parameters.

**Instructions:**
1. Upload an image file (JPG, JPEG, PNG, BMP).
2. The application will process the image and display the simulated heatmaps.
""")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert('RGB')
        
        with st.spinner("Processing image and generating heatmaps... This may take a moment."):
            original_image, surface_temp, air_temp, env_temp = generate_heatmaps_data(image)

        st.success("Heatmaps generated successfully!")

        # Plot heatmaps
        st.subheader("Simulated Temperature Heatmaps")

        all_temps = np.concatenate([surface_temp.flatten(), air_temp.flatten(), env_temp.flatten()])
        vmin, vmax = np.min(all_temps), np.max(all_temps)

        fig, axes = plt.subplots(2, 2, figsize=(18, 14)) # Adjusted figure size for better display
        fig.suptitle('Simulated Temperature Heatmaps from Image', fontsize=20)

        # Original Image
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('Original Image', fontsize=16)
        axes[0, 0].axis('off')

        # Surface Temperature
        im1 = axes[0, 1].imshow(surface_temp, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[0, 1].set_title(f'Surface Temperature (°C)', fontsize=16)
        axes[0, 1].axis('off')

        # Air Temperature
        axes[1, 0].imshow(air_temp, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[1, 0].set_title(f'Air Temperature (°C)', fontsize=16)
        axes[1, 0].axis('off')

        # Environment Temperature (MRT)
        axes[1, 1].imshow(env_temp, cmap='inferno', vmin=vmin, vmax=vmax)
        axes[1, 1].set_title(f'Environment Temperature (MRT) (°C)', fontsize=16)
        axes[1, 1].axis('off')

        # Colorbar
        cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.7, label='Temperature (°C)')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Temperature (°C)', fontsize=14)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
        st.pyplot(fig)

    except Exception as e:
        st.error(f"An error occurred: {e}")
        st.info("Please ensure you've uploaded a valid image file.")
