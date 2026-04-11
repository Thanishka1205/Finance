import os
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_folder(url: str, output_dir: str = "./data"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    logger.info(f"Downloading Google Drive folder: {url} into {output_dir}")
    
    # We use gdown to download the folder contents
    try:
        # Note: installing gdown `pip install gdown` is required
        # Note: gdown --folder sometimes requires specific permissions, but works for public folders
        cmd = ["gdown", "--folder", url, "-O", output_dir]
        subprocess.run(cmd, check=True)
        logger.info("Download completed.")
    except Exception as e:
        logger.error(f"Error downloading folder: {e}")
        logger.warning("\nIf gdown fails, please manually download the folder from Google Drive and place the PDFs in the './data' directory.")

if __name__ == "__main__":
    drive_url = "https://drive.google.com/drive/folders/1wrMUKpyVw_DSr6T_rCaPLt9NXsFbYID_?usp=drive_link"
    download_folder(drive_url)
