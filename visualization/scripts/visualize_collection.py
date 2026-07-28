import os
import cv2
import numpy as np
from omegaconf import OmegaConf

def load_images_from_folder(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
    return images

def highlight_differences(ref_img, img):
    # Convert to grayscale (better for difference detection)
    gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    diff = cv2.absdiff(gray_ref, gray_img)
    
    # Enhance differences (scale up to make subtle changes visible)
    diff_enhanced = cv2.convertScaleAbs(diff, alpha=40.0, beta=0)
    thresh = diff_enhanced.copy()
    
    # Create a red mask where differences are detected
    red_mask = np.zeros_like(img)
    red_mask[thresh > 5] = (0, 0, 255)  # Set differing pixels to red
    
    # Blend the red mask with the original image
    result = cv2.addWeighted(img, 0.7, red_mask, 0.3, 0)
    
    return result, thresh

def add_label(img, text, position=(10, 30)):
    """Add text label to image"""
    labeled_img = img.copy()
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    # Add black outline for better visibility
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return labeled_img

def resize_to_target(img, target_width, target_height):
    """Resize image to target dimensions while maintaining aspect ratio"""
    h, w = img.shape[:2]
    
    # Calculate scaling factor to fit within target dimensions
    scale = min(target_width / w, target_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(img, (new_w, new_h))
    
    # Create canvas with target size and center the image
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - new_h) // 2
    x_offset = (target_width - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas

def combine_images_grid(images, labels, grid_cols=3):
    """Combine images in a grid layout with labels"""
    if len(images) != len(labels):
        raise ValueError("Number of images must match number of labels")
    
    # Calculate grid dimensions
    grid_rows = (len(images) + grid_cols - 1) // grid_cols
    
    # Target size for each cell
    cell_width = 400
    cell_height = 300
    
    # Resize all images and add labels
    processed_images = []
    for img, label in zip(images, labels):
        # Handle grayscale images
        if img is None:
            img = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Resize to fit cell
        resized = resize_to_target(img, cell_width, cell_height)
        
        # Add label
        labeled = add_label(resized, label)
        processed_images.append(labeled)
    
    # Fill remaining cells with black images if needed
    while len(processed_images) < grid_rows * grid_cols:
        blank = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
        processed_images.append(blank)
    
    # Combine into grid
    grid_rows_list = []
    for r in range(grid_rows):
        row_images = processed_images[r * grid_cols:(r + 1) * grid_cols]
        row = np.hstack(row_images)
        grid_rows_list.append(row)
    
    combined = np.vstack(grid_rows_list)
    return combined

if __name__ == "__main__":
    script_parent_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = OmegaConf.load(os.path.join(script_parent_directory, "cfg/data_visualizer.yaml"))
    experiment_path = cfg.base
    # make sure experiment_path include the extracted_* folder, if not retrieve it from its child folders
    if not os.path.basename(experiment_path).startswith("extracted_"):
        for item in os.listdir(experiment_path):
            if item.startswith("extracted_") and os.path.isdir(os.path.join(experiment_path, item)):
                experiment_path = os.path.join(experiment_path, item)
                break
    
    # Define all image sources
    image_sources = {
        'digit_right': f'{experiment_path}/digit_right_frames',
        'digit_left': f'{experiment_path}/digit_left_frames',
        'rgb_color_D405': f'{experiment_path}/rsD405_color_images',
        'rgb_color_D435': f'{experiment_path}/rsD435_color_images',
        'rgb_color_orbbec': f'{experiment_path}/orbbec_color_images',
    }
    
    # Load images from all sources
    loaded_images = {}
    for source_name, folder_path in image_sources.items():
        if os.path.exists(folder_path):
            images = load_images_from_folder(folder_path)
            if images:
                loaded_images[source_name] = images
                print(f"Loaded {len(images)} images from {source_name}")
            else:
                print(f"Warning: No images found in {folder_path}")
        else:
            print(f"Warning: Path does not exist: {folder_path}")
    
    if not loaded_images:
        print("No images loaded from any source.")
        exit()
    
    # Use first available source to determine number of frames
    first_source = list(loaded_images.keys())[0]
    num_frames = len(loaded_images[first_source])
    
    # Reference frame index
    ref_idx = 3
    
    # Create reference images display
    ref_images = []
    ref_labels = []
    
    for source_name, images in loaded_images.items():
        if len(images) > ref_idx:
            img = images[ref_idx]
            if source_name == 'rgb_color':
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ref_images.append(img)
            ref_labels.append(f"Ref: {source_name.replace('_', ' ').title()}")
    
    # Show reference images
    print(f"\nDisplaying reference images (frame {ref_idx})")
    ref_combined = combine_images_grid(ref_images, ref_labels, grid_cols=3)
    cv2.imshow('Reference Images', ref_combined)
    cv2.waitKey(1000)  # Show for 1 second
    
    # Iterate through all frames
    start_frame = 4
    for i in range(start_frame, num_frames):
        print(f"\nProcessing frame {i}...")
        
        display_images = []
        display_labels = []
        
        # Collect all available images for current frame
        for source_name, images in loaded_images.items():
            if len(images) > i:
                img = images[i].copy()
                
                # Special handling for RGB color images
                if source_name == 'rgb_color':
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Optional: Add difference highlighting for digit sensors
                # if source_name in ['digit_right', 'digit_left'] and len(images) > ref_idx:
                #     ref_img = images[ref_idx]
                #     img, _ = highlight_differences(ref_img, img)
                
                display_images.append(img)
                display_labels.append(f"{source_name.replace('_', ' ').title()} - Frame {i}")
        
        if not display_images:
            print(f"No images available for frame {i}")
            continue
        
        # Determine grid layout based on number of images
        num_images = len(display_images)
        if num_images <= 3:
            grid_cols = num_images
        elif num_images <= 6:
            grid_cols = 3
        else:
            grid_cols = 4
        
        # Combine all images into one display
        combined_display = combine_images_grid(display_images, display_labels, grid_cols=grid_cols)
        
        # Show combined display
        cv2.imshow('Multi-Source Optical Touch Sensing Visualization', combined_display)
        
        # Wait for key press (0 = wait indefinitely, any positive number = wait that many ms)
        key = cv2.waitKey(1)
        
        # Press 'q' to quit
        if key == ord('q'):
            print("Quitting...")
            break
        # Press 's' to save current frame
        elif key == ord('s'):
            output_path = f'frame_{i}_combined.png'
            cv2.imwrite(output_path, combined_display)
            print(f"Saved frame to {output_path}")
    
    cv2.destroyAllWindows()
    print("\nVisualization complete!")