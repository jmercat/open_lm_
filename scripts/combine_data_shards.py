import os
import shutil

# Create the target directory if it doesn't exist
target_dir = "/media/jeanmercat/471dbe07-0fd5-429a-b5d9-63c4eb5824b4/Code/open_lm/preproc_data/starcoder/tars-2048-v1"
if not os.path.exists(target_dir):
    os.mkdir(target_dir)

# Initialize a counter for the new filenames
counter = 0

# Loop through the 16 directories
for i in range(16):
    src_dir = os.path.join("/media/jeanmercat/471dbe07-0fd5-429a-b5d9-63c4eb5824b4/Code/open_lm/preproc_data/starcoder/2048-v1", str(i))

    # List all shard files in the current directory
    files = [f for f in os.listdir(src_dir) if f.startswith("shard-")]
    
    # Sort the files to keep original order
    files.sort()
    
    # Loop through each file to move and rename it
    for f in files:
        src_path = os.path.join(src_dir, f)
        target_path = os.path.join(target_dir, f"shard-{counter:08d}.tar")
        
        shutil.move(src_path, target_path)
        
        # Increment counter
        counter += 1