import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# --- Simulation Parameters (Inspired by ENVI-met data) ---

# Define material properties: Albedo is reflectivity (0=absorbs all, 1=reflects all)
# A high albedo leads to lower surface temperatures.
MATERIALS = {
    # Material Name: {albedo, reference_color_rgb}
    'asphalt':       {'albedo': 0.10, 'color': (48, 48, 48)},
    'concrete':      {'albedo': 0.35, 'color': (128, 128, 128)},
    'building':      {'albedo': 0.40, 'color': (139, 69, 19)},
    'vegetation':    {'albedo': 0.25, 'color': (34, 139, 34)},
    'water':         {'albedo': 0.08, 'color': (70, 130, 180)},
    'sky':           {'albedo': 1.00, 'color': (135, 206, 235)} # Special case
}

# Environmental conditions
BASE_AIR_TEMP_C = 32.0  # Ambient air temperature in Celsius
SOLAR_RADIATION_W_M2 = 900.0 # Incident solar radiation in Watts per square meter

# --- Custom K-Means Implementation (without scikit-learn) ---
def custom_kmeans(pixels, n_clusters, max_iters=100, tol=1e-4):
    """
    Performs K-Means clustering on the given pixel data.
    pixels: (N, 3) array of RGB pixel values (0-1 range).
    n_clusters: Number of clusters (material types).
    """
    # 1. Initialize centroids randomly
    # Pick n_clusters random indices from the pixels
    np.random.seed(42) # for reproducibility
    initial_indices = np.random.choice(pixels.shape[0], n_clusters, replace=False)
    centroids = pixels[initial_indices]

    for i in range(max_iters):
        # 2. Assignment Step: Assign each pixel to the closest centroid
        # Calculate distances from each pixel to all centroids
        # Reshape pixels for broadcasting (N, 1, 3) - each pixel becomes a row in a 3D array
        # Reshape centroids for broadcasting (1, K, 3) - each centroid becomes a column in a 3D array
        # Result of subtraction (N, K, 3)
        distances = np.sqrt(np.sum((pixels[:, np.newaxis, :] - centroids[np.newaxis, :, :])**2, axis=2))
        
        # Find the index of the closest centroid for each pixel
        labels = np.argmin(distances, axis=1)

        # 3. Update Step: Recalculate centroids
        new_centroids = np.array([pixels[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                                  for k in range(n_clusters)])
        
        # Check for convergence
        if np.linalg.norm(new_centroids - centroids) < tol:
            break
        centroids = new_centroids
    
    return labels, centroids

def segment_image_by_color(image, n_clusters=6):
    """
    Segments the image into a specified number of clusters using custom K-Means
    to represent different material types.
    """
    # Resize for faster processing
    img_small = image.resize((100, 100), Image.Resampling.LANCZOS)
    img_array = np.array(img_small, dtype=np.float64) / 255
    
    # Reshape the image to be a list of pixels (N_pixels, 3)
    pixels = img_array.reshape((-1, 3))
    
    # Use custom K-Means
    small_image_labels, dominant_colors = custom_kmeans(pixels, n_clusters)
    
    # To apply to the original image size, we need to predict labels for original pixels
    # This involves re-calculating distances for every pixel in the original image
    original_pixels = np.array(image, dtype=np.float64) / 255
    original_pixels = original_pixels.reshape((-1, 3))

    # Assign each original pixel to the closest dominant color (centroid)
    distances_to_centroids = np.sqrt(np.sum((original_pixels[:, np.newaxis, :] - dominant_colors[np.newaxis, :, :])**2, axis=2))
    labels = np.argmin(distances_to_centroids, axis=1)
    
    return labels.reshape(image.height, image.width), dominant_colors

def classify_materials(dominant_colors):
    """
    Matches the dominant colors from the image to the predefined material list
    based on the closest color.
    """
    material_map = {}
    for i, color in enumerate(dominant_colors):
        # Convert color back to 0-255 scale
        color_255 = color * 255
        min_dist = float('inf')
        best_material = None
        for name, properties in MATERIALS.items():
            # Calculate Euclidean distance in RGB space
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
    st.info("Step 1: Segmenting image into material classes (using custom K-Means)...")
    segmented_map, dominant_colors = segment_image_by_color(image)
    material_map = classify_materials(dominant_colors)
    
    albedo_map = np.zeros(segmented_map.shape)
    for label, material_name in material_map.items():
        albedo_map[segmented_map == label] = MATERIALS[material_name]['albedo']

    # 2. Run simulation to generate temperature maps
    st.info("Step 2: Simulating temperatures based on material properties...")
    
    # --- Surface Temperature Simulation ---
    absorbed_radiation = SOLAR_RADIATION_W_M2 * (1 - albedo_map)
    temp_rise_factor = 0.045
    surface_temp = BASE_AIR_TEMP_C + (absorbed_radiation * temp_rise_factor)
    
    for label, material_name in material_map.items():
        if material_name == 'vegetation':
            surface_temp[segmented_map == label] -= 6.0
        elif material_name == 'water':
            surface_temp[segmented_map == label] -= 8.0
        elif material_name == 'sky':
            # Sky is a special case, assume a cooler ambient temperature
            surface_temp[segmented_map == label] = 10.0

    # --- Air Temperature Simulation ---
    # Air temperature is influenced by surface temperature but smoothed out
    air_temp = BASE_AIR_TEMP_C + (surface_temp - BASE_AIR_TEMP_C) * 0.4
    air_temp = gaussian_filter(air_temp, sigma=5) # Apply Gaussian filter for smoothing

    # --- Environment Temperature (Mean Radiant Temperature) Simulation ---
    # MRT is largely influenced by surrounding surfaces, so smoothed surface temp
    env_temp = gaussian_filter(surface_temp, sigma=20) # Larger sigma for more smoothing

    return image, surface_temp, air_temp, env_temp

# --- Streamlit Application ---
st.set_page_config(page_title="Image to Urban Heatmap Generator", layout="wide")
st.title("Image to Urban Heatmap Generator")

st.markdown("""
This application takes an image of an urban area, segments it into different material types
(e.g., asphalt, concrete, vegetation, water, buildings, sky) using a **custom K-Means algorithm (no scikit-learn)**,
and then simulates and visualizes Surface, Air, and Mean Radiant (Environment) Temperatures
based on ENVI-met inspired parameters.

**How to use:**
1.  **Download your image from Google Drive:** If your image is on Google Drive, please download it to your computer first.
2.  **Upload the image:** Use the "Choose an image..." button below to upload your local image file.
3.  The application will process the image and display the simulated heatmaps.
""")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    try:
        # Read the uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        
        with st.spinner("Processing image and generating heatmaps... This may take a moment."):
            original_image, surface_temp, air_temp, env_temp = generate_heatmaps_data(image)

        st.success("Heatmaps generated successfully!")

        # Plot heatmaps
        st.subheader("Simulated Temperature Heatmaps")

        # Determine min/max for consistent color scales across all heatmaps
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

        # Colorbar for all plots
        cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.7, label='Temperature (°C)')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Temperature (°C)', fontsize=14)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
        st.pyplot(fig) # Display the matplotlib figure in Streamlit

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
        st.info("Please ensure you've uploaded a valid image file (JPG, JPEG, PNG, or BMP).")
