import requests
from requests.auth import HTTPBasicAuth
import os
import zipfile

# Function to read username and password from the config file
def read_credentials(config_file):
    credentials = {}
    with open(config_file, 'r') as file:
        for line in file:
            key, value = line.strip().split('=')
            credentials[key.strip()] = value.strip()
    return credentials['username'], credentials['password']

# The URL for downloading the latest file (replace FILE_NAME with the actual file name or ID)
download_url = 'https://portal.drugbank.com/downloads/Quiver Bioscience - DrugBank - MySQL/latest'

# Local file path to save the downloaded file
local_filename = 'drugbank_latest.zip'

def download_file(url, local_filename, username, password):
    # Download the file with HTTP Basic Authentication
    with requests.get(url, auth=HTTPBasicAuth(username, password), stream=True) as r:
        r.raise_for_status()
        with open(local_filename, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"File downloaded: {local_filename}")

def unzip_file(zip_filepath, extract_dir):
    # Check if the directory exists, if not create it
    if not os.path.exists(extract_dir):
        os.makedirs(extract_dir)

    # Unzip the file into the specified directory
    with zipfile.ZipFile(zip_filepath, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"File unzipped to: {extract_dir}")

if __name__ == "__main__":
    # Read credentials from the 'drugbank.cnf' file
    config_file = 'drugbank.cnf'
    username, password = read_credentials(config_file)

    # Download the latest file
    download_file(download_url, local_filename, username, password)

    # Unzip the downloaded file into the 'unzipped' subdirectory
    unzip_dir = 'unzipped'
    unzip_file(local_filename, unzip_dir)
