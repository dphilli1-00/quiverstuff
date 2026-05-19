import configparser
import os
from download_latest_files import download_file, unzip_file, read_credentials
from add_qsid_to_drugbank_eris import add_qsids_to_drugbank

def load_mysql_credentials(config_path):
    # Initialize the configparser
    config = configparser.ConfigParser()

    # Read the .my.cnf file
    if os.path.exists(config_path):
        config.read(config_path)

        # Extract the user and password from the config file
        user = config.get('client', 'user')
        password = config.get('client', 'password')

        return user, password
    else:
        raise FileNotFoundError(f"{config_path} does not exist")


def run_loading_script():
    # Path to the credentials file
    credentials_file = '/home/ec2-user/.my.cnf'

    # Load credentials
    user, password = load_mysql_credentials(credentials_file)

    # Define the command and arguments for loadingScriptRDS.py
    command = [
        'python3', 'loadingScriptRDS.py',
        '-r', 'unzipped',
        '-t', '3306',
        '-u', user,
        '-p', password,
        '--type', 'MySQL',
        '--host', 'qstate-aurora.cooungggppiv.us-east-1.rds.amazonaws.com',
        '-d', 'drugbank',
        '--drop'
    ]

    # Execute the command
    os.system(' '.join(command))

    return

def run_scripts():
    # Step 1: Download the latest files
    print("Downloading latest files...")

    # Read the credentials from 'drugbank.cnf' (used in download_latest_files.py)
    config_file = '/home/ec2-user/drugbank.cnf'
    username, password = read_credentials(config_file)

    # Set the URL and local filename for the download
    download_url = 'https://portal.drugbank.com/downloads/Quiver Bioscience - DrugBank - MySQL/latest'
    local_filename = 'drugbank_latest.zip'

    # Download the file
    download_file(download_url, local_filename, username, password)

    # Unzip the file into the 'unzipped' directory
    unzip_dir = 'unzipped'
    unzip_file(local_filename, unzip_dir)

    # Step 2: Run the loading script after downloading and unzipping
    print("Running loadingScriptRDS.py...")
    run_loading_script()

    # Step 3: Run the qsid ID loading script
    print("Running add_qsids_to_drugbank_eris.py...")
    add_qsids_to_drugbank()


if __name__ == "__main__":
    run_scripts()
