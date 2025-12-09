import subprocess
import os
def extract_single_clip(input_video_path, output_video_path, start_time, end_time):
    """
    Extract a single video clip - fast and simple

    Args:
        input_video_path: Path to input video
        output_video_path: Path to output video  
        start_time: (minutes, seconds) tuple for start
        end_time: (minutes, seconds) tuple for end
    """
    # Convert (min, sec) to HH:MM:SS format
    start_str = f"00:{start_time[0]:02d}:{start_time[1]:02d}"
    end_str = f"00:{end_time[0]:02d}:{end_time[1]:02d}"

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    # FFmpeg command - stream copy for maximum speed
    cmd = [
        'ffmpeg',
        '-i', input_video_path,
        '-ss', start_str,          # Start time
        '-to', end_str,            # End time
        '-c', 'copy',              # Copy without re-encoding (FASTEST)
        '-avoid_negative_ts', 'make_zero',  # Fix timestamp issues
        '-y',                      # Overwrite output
        output_video_path
    ]
    cmd = [
        "ffmpeg",
        "-i", input_video_path,
        "-ss", start_str,
        "-to", end_str,        
        "-c:v", "copy",
        "-an",                    # no audio
        "-avoid_negative_ts", "make_zero",
        "-y",
        output_video_path
    ]


    print(f"Extracting clip from {start_str} to {end_str}...")
    print(f"Input: {input_video_path}")
    print(f"Output: {output_video_path}")

    try:
        # Run FFmpeg
        result = subprocess.run(cmd, capture_output=True, text=True)
    
        if result.returncode == 0:
            print("✅ Success!")
            # Show file size
            if os.path.exists(output_video_path):
                size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
                print(f"📁 Output file size: {size_mb:.2f} MB")
        else:
            print(f"❌ Error occurred:")
            print(result.stderr)

    except Exception as e:
        print(f"❌ Exception: {e}")

# Your settings
input_video = "compress/test_vid_7.mp4"
output_video = "inputs/test_vid_7_2.mp4"

# Time range (minutes, seconds)
start_time = (9, 40)   # Start at 0:00
end_time = (9, 59)     # End at 0:08

# Extract the clip
extract_single_clip(input_video, output_video, start_time, end_time)