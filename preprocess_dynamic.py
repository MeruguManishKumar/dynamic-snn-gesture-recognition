# preprocess_dynamic.py
import os
import numpy as np
from tqdm import tqdm

def main():
    print("\n" + "="*50)
    print("DYNAMIC GESTURE PREPROCESSING")
    print("="*50)
    
    # Setup paths
    RECORDED_DIR = "recorded_dynamic"  # Updated line
    OUTPUT_DIR = "preprocessed_dynamic"
    
    # Check if we have any recorded gestures
    if not os.path.exists(RECORDED_DIR):
        print(f"Error: '{RECORDED_DIR}' folder not found!")
        return
    
    # Get list of recorded gestures
    gestures = [d for d in os.listdir(RECORDED_DIR) 
               if os.path.isdir(os.path.join(RECORDED_DIR, d))]
    
    if not gestures:
        print("No gesture folders found.")
        return
    
    print("\nFound these recorded gestures:")
    for i, g in enumerate(gestures, 1):
        print(f"{i}. {g.replace('_', ' ')}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\nStarting preprocessing...")
    
    for gesture_dir in gestures:
        gesture_name = gesture_dir.replace('_', ' ')
        print(f"\nProcessing: {gesture_name}")
        
        # Get all npz files for this gesture
        gesture_path = os.path.join(RECORDED_DIR, gesture_dir)
        npz_files = [f for f in os.listdir(gesture_path) if f.endswith(".npz")]
        
        for npz_file in tqdm(npz_files, desc=gesture_name):
            file_path = os.path.join(gesture_path, npz_file)
            try:
                # Load the existing npz file
                data = np.load(file_path, allow_pickle=True)
                
                # Get the landmarks from the file
                landmarks = data['landmarks']
                
                # Create output filename
                base_name = os.path.splitext(npz_file)[0]
                output_file = os.path.join(OUTPUT_DIR, f"{gesture_dir}_{base_name}.npz")
                
                # Save with the expected format
                np.savez_compressed(output_file, landmarks=landmarks, label=gesture_name)
            except Exception as e:
                print(f"Error processing {npz_file}: {e}")
                continue
    
    print("\nPreprocessing complete!")
    print(f"Preprocessed data saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()