# record_dynamic.py
import cv2, os, numpy as np
import mediapipe as mp
from tqdm import tqdm

FRAMES_PER_SEQ = 15
MIN_SAMPLES_PER_GESTURE = 150  # Minimum number of samples required per gesture
OUT_DIR = "recorded_dynamic"
os.makedirs(OUT_DIR, exist_ok=True)

# Create a timestamp for this recording session
from datetime import datetime
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

def get_gesture_names():
    """Get gesture names from user with validation"""
    GESTURES = []
    print("\n" + "="*60)
    print("DYNAMIC GESTURE RECORDING SETUP")
    print("="*60)
    print("\nEnter gesture names with spaces (e.g., 'want water', 'come here')")
    print("Type 'done' when you've entered all gestures.\n")
    
    while True:
        gesture = input("Enter gesture name (or 'done' to finish): ").strip()
        
        if gesture.lower() == 'done':
            if not GESTURES:
                print("❌ Please enter at least one gesture!")
                continue
            break
            
        if not gesture:
            print("❌ Gesture name cannot be empty!")
            continue
            
        if len(gesture.split()) == 1 and len(gesture) < 2:
            print("❌ Gesture name should be at least 2 characters or use multiple words")
            continue
            
        if gesture in GESTURES:
            print(f"❌ '{gesture}' is already in the list!")
            continue
            
        GESTURES.append(gesture)
        print(f"✅ Added '{gesture}'. Current gestures: {', '.join(GESTURES)}")
    
    print(f"\nWill record these {len(GESTURES)} gestures: {', '.join(GESTURES)}")
    print(f"Each gesture will be recorded at least {MIN_SAMPLES_PER_GESTURE} times.")
    return GESTURES

# Get gesture names from user
GESTURES = get_gesture_names()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # Enable detection of up to 2 hands
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_landmarks_from_results(results):
    """Extract landmarks for both hands if present.
    Returns a flat array of [left_hand_landmarks, right_hand_landmarks] or zeros if not detected.
    Each hand has 21 landmarks with x,y,z coordinates (total 63 values per hand)."""
    left_hand = np.zeros(63)  # 21 landmarks * 3 (x,y,z)
    right_hand = np.zeros(63)
    
    if results.multi_hand_landmarks:
        # Get handedness (left/right) for each detected hand
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, 
                                            results.multi_handedness):
            # Extract landmarks
            pts = []
            for p in hand_landmarks.landmark:
                pts.extend([p.x, p.y, p.z])
            
            # Determine if it's left or right hand
            hand_label = handedness.classification[0].label.lower()
            if hand_label == 'left':
                left_hand = np.array(pts)
            else:  # 'right' or unknown
                right_hand = np.array(pts)
    
    # Concatenate left and right hand landmarks
    return np.concatenate([left_hand, right_hand])

cap = cv2.VideoCapture(0)

def draw_ui(frame, gesture, sample_count, total_samples, status, recording_frames=None, max_frames=FRAMES_PER_SEQ):
    """Helper function to draw the UI elements on the frame"""
    h, w = frame.shape[:2]
    
    # Draw border based on status
    border_color = {
        'ready': (0, 255, 0),    # Green
        'recording': (0, 0, 255), # Red
        'saving': (0, 255, 255)   # Yellow
    }.get(status, (255, 255, 255))  # Default white
    
    border_size = 10
    cv2.rectangle(frame, (0, 0), (w, h), border_color, border_size)
    
    # Draw header with gesture info
    cv2.putText(frame, f"GESTURE: {gesture.upper()}", (20, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Draw progress
    progress = f"Sample: {sample_count + 1}/{total_samples}"
    cv2.putText(frame, progress, (20, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw status
    status_text = f"Status: {status.upper()}"
    cv2.putText(frame, status_text, (20, 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw recording progress bar if recording
    if recording_frames is not None:
        progress_ratio = min(1.0, len(recording_frames) / max_frames)
        bar_width = int(w * 0.8)
        bar_x = (w - bar_width) // 2
        bar_y = h - 50
        
        # Background of progress bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 20), 
                     (100, 100, 100), -1)
        # Progress
        cv2.rectangle(frame, (bar_x, bar_y), 
                     (bar_x + int(bar_width * progress_ratio), bar_y + 20), 
                     (0, 255, 0), -1)
        
        # Progress text
        progress_text = f"{len(recording_frames)}/{max_frames} frames"
        text_size = cv2.getTextSize(progress_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.putText(frame, progress_text, 
                   (w // 2 - text_size[0] // 2, bar_y + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Draw instructions
    instructions = [
        "SPACE: Start/Stop recording",
        "N: Next gesture",
        "R: Retry last sample",
        "Q: Quit recording"
    ]
    
    for i, text in enumerate(instructions):
        cv2.putText(frame, text, (w - 300, 40 + i * 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame

def record_gesture_samples(gesture, num_samples=MIN_SAMPLES_PER_GESTURE):
    """Record multiple samples for a single gesture with interactive controls"""
    print(f"\n{'='*60}")
    print(f"RECORDING GESTURE: {gesture.upper()}")
    print("="*60)
    print("\nINSTRUCTIONS:")
    print("1. Press SPACEBAR to start/stop recording")
    print("2. Press 'n' to confirm and move to next gesture")
    print("3. Press 'r' to retry the last recording")
    print("4. Press 'q' to quit")
    print(f"\nTarget: {num_samples} samples of '{gesture}'\n")
    print('-'*60)
    
    # Create gesture directory with timestamp
    gesture_dir = os.path.join(OUT_DIR, f"{gesture.replace(' ', '_')}_{TIMESTAMP}")
    os.makedirs(gesture_dir, exist_ok=True)
    
    # Check for existing samples
    existing_samples = len([f for f in os.listdir(gesture_dir) if f.endswith('.npz')])
    sample_count = existing_samples
    
    if existing_samples > 0:
        print(f"Found {existing_samples} existing samples. Will add more to reach {num_samples}.")
    
    # Main recording loop
    recording = False
    status_override = None
    
    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            continue
            
        # Process frame for hand detection
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)
        
        # Get landmarks
        lm = extract_landmarks_from_results(res)
        
        # Check hand detection
        left_hand_detected = not np.all(lm[:63] == 0)
        right_hand_detected = not np.all(lm[63:] == 0)
        hand_detected = left_hand_detected or right_hand_detected
        
        # Handle recording state
        if recording:
            if not hasattr(record_gesture_samples, 'seq'):
                record_gesture_samples.seq = []
                record_gesture_samples.frames_for_video = []
            
            # Add frame to sequence if hand is detected
            if hand_detected:
                record_gesture_samples.seq.append(lm)
                record_gesture_samples.frames_for_video.append(frame.copy())
            
            # Check if we've reached max frames
            if len(record_gesture_samples.seq) >= FRAMES_PER_SEQ:
                status_override = 'saving'
                
                # Save the recorded sequence
                save_gesture_sample(
                    gesture_dir, 
                    sample_count, 
                    np.stack(record_gesture_samples.seq[:FRAMES_PER_SEQ]), 
                    record_gesture_samples.frames_for_video[:FRAMES_PER_SEQ],
                    gesture
                )
                sample_count += 1
                print(f"✅ Saved sample {sample_count}/{num_samples}")
                
                # Clear the sequence
                del record_gesture_samples.seq
                del record_gesture_samples.frames_for_video
        
        # Draw hand landmarks if detected
        if res.multi_hand_landmarks:
            for hand_landmarks in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # Draw UI
        status_text = status_override if status_override else ('recording' if recording else 'ready')
        status_override = None
        if hasattr(record_gesture_samples, 'seq'):
            frame = draw_ui(frame, gesture, sample_count, num_samples, status_text, 
                          record_gesture_samples.seq)
        else:
            frame = draw_ui(frame, gesture, sample_count, num_samples, status_text)
        
        # Display hand detection status
        if not hand_detected and recording:
            cv2.putText(frame, "NO HANDS DETECTED!", (frame.shape[1]//2 - 100, 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Record", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space to toggle recording
            if not recording and not hasattr(record_gesture_samples, 'seq'):
                # Start new recording
                recording = True
                print(f"\n🟢 Started recording sample {sample_count + 1}")
            elif recording:
                # Stop current recording
                recording = False
                print("⏹️  Stopped recording")
                
        elif key == ord('r') and not recording:  # Retry last sample
            if hasattr(record_gesture_samples, 'seq'):
                del record_gesture_samples.seq
                del record_gesture_samples.frames_for_video
                print("🔄 Retrying last sample")
                
        elif key == ord('n') and not recording:  # Next gesture
            if hasattr(record_gesture_samples, 'seq'):
                # Save current recording
                if len(record_gesture_samples.seq) >= 5:  # Minimum frames to save
                    save_gesture_sample(
                        gesture_dir, 
                        sample_count, 
                        np.stack(record_gesture_samples.seq), 
                        record_gesture_samples.frames_for_video,
                        gesture
                    )
                    sample_count += 1
                    print(f"✅ Saved sample {sample_count}/{num_samples}")
                del record_gesture_samples.seq
                del record_gesture_samples.frames_for_video
            if sample_count >= num_samples:
                break
                
        elif key == ord('q'):  # Quit
            print("\nQuitting recording...")
            cv2.destroyAllWindows()
            return sample_count
    
    print(f"\n✅ Completed recording {sample_count} samples for '{gesture}'")
    cv2.destroyAllWindows()
    return sample_count

def save_gesture_sample(gesture_dir, sample_idx, landmarks, frames, gesture_name):
    """Save a single gesture sample with video and landmarks"""
    # Save landmarks
    npz_path = os.path.join(gesture_dir, f"sample_{sample_idx:03d}.npz")
    np.savez_compressed(npz_path, landmarks=landmarks, label=gesture_name)
    
    # Save video
    if frames:
        height, width = frames[0].shape[:2]
        video_path = os.path.join(gesture_dir, f"sample_{sample_idx:03d}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 20.0, (width, height))
        for frame in frames:
            out.write(frame)
        out.release()

# Main recording loop
for gesture in GESTURES:
    samples_recorded = record_gesture_samples(gesture)
    print(f"\n✅ Completed recording {samples_recorded} samples for '{gesture}'")
    
    # Ask if user wants to continue with next gesture
    if gesture != GESTURES[-1]:  # If not the last gesture
        print("\nPress 'n' for next gesture or 'q' to quit")
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('n') or key == ord('q'):
                break
        if key == ord('q'):
            break
# Clean up
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*60)
print("RECORDING COMPLETE!")
print("="*60)
print(f"\nSamples recorded for each gesture:")
for gesture in GESTURES:
    gesture_dir = os.path.join(OUT_DIR, f"{gesture.replace(' ', '_')}_{TIMESTAMP}")
    if os.path.exists(gesture_dir):
        num_samples = len([f for f in os.listdir(gesture_dir) if f.endswith('.npz')])
        print(f"- {gesture}: {num_samples} samples")
    else:
        print(f"- {gesture}: No samples recorded")

print("\nNext steps:")
print("1. Run 'python preprocess_dynamic.py' to process the recorded gestures")
print("2. Then run 'python train.py --model dynamic --epochs 100' to train the model")

# Clean up
cap.release()
cv2.destroyAllWindows()
