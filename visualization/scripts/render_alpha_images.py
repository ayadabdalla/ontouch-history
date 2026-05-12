import os
import numpy as np
from PIL import Image

def render_alpha_image(rgb_path, mask_path):
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L")) / 255.0
    alpha = np.ones_like(mask)  # You can modify this if you want partial transparency
    rgba = np.dstack((rgb, (mask * alpha * 255).astype(np.uint8)))
    return Image.fromarray(rgba, "RGBA")

def process_directory(rgb_dir, mask_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    rgb_files = sorted([f for f in os.listdir(rgb_dir) if f.endswith(".png")])
    
    for rgb_file in rgb_files:
        rgb_path = os.path.join(rgb_dir, rgb_file)
        mask_file = f"mask_{rgb_file}"
        mask_path = os.path.join(mask_dir, mask_file)
        
        if not os.path.exists(mask_path):
            print(f"Mask not found for {rgb_file}, skipping.")
            continue
        
        rgba_image = render_alpha_image(rgb_path, mask_path)
        output_path = os.path.join(output_dir, f"alpha_{rgb_file}")
        rgba_image.save(output_path)
        print(f"Saved: {output_path}")

if __name__ == "__main__":
    # === Option 1: Process a single image ===
    # rgb_image = "/path/to/single/rgb_image.png"
    # mask_image = "/path/to/single/mask_image.png"
    # rgba_image = render_alpha_image(rgb_image, mask_image)
    # rgba_image.save("output/alpha_rendered_image.png")
    # rgba_image.show()

    # === Option 2: Process an entire directory ===
    rgb_dir = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1753781977/rsD435_color_images"
    mask_dir = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1753781977/sam2-vid_output/rs_d435"
    output_dir = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1753781977/alpha_frames/rs_d435"
    # Ensure the output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    process_directory(rgb_dir, mask_dir, output_dir)
