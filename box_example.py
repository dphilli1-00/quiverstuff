from boxsdk import JWTAuth
import logging
from boxsdk import OAuth2, Client
from boxsdk import object as box_object
import os

auth = JWTAuth(
    client_id='tj5senn58f08obgm7qgf4ygrjknbnl01',
    client_secret='Es6riX9LvXPAJHQUm5WP3BZDUVssMA6P',
    enterprise_id='37517700',
    jwt_key_id='fsdyh71d', # not really sure about this...
    rsa_private_key_file_sys_path='./CERT2.PEM',
    rsa_private_key_passphrase='ff83d31ed69688d00f0528e5b38482c1'
    #    store_tokens=your_store_tokens_callback_method,
)
user_id = '13431934462'
user_id = '3624473226'
client = Client(auth)
user=client.user(user_id = user_id)
files = {'download test.docx':"742541904481"}
for filename,file_id in files.items():
    box_file = client.as_user(user).file(file_id=file_id).get()
    output_file = open(box_file.name, 'wb')
    box_file.download_to(output_file)
logging.info("Done")
