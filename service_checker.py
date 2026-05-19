#/usr/bin/env
import datetime
import json
import pytz
import logging
import requests
import subprocess
import socket

alert_cutoff = datetime.timedelta(hours=4)
# token is assigned to hipchat user "Notification Daemon" (qsdaemon@gmail.com)
hipchat_token = 'AexlJhMg2pRTCQH1gMRZwsgzterSLAiMFmid4MFA'
hipchat_room_id = '4687960' # server warnings
suggested_action = "Someone should probably take a look."

def delta_to_hms(delta):
    hours, remainder = divmod(delta.total_seconds(),3600)
    minutes, seconds = divmod(remainder,60)
    return int(hours),int(minutes),int(seconds)

def get_run_time(instance):
    launch_time = instance.get('LaunchTime',None)
    launch_time = launch_time.astimezone(pytz.utc)
    now = datetime.datetime.utcnow().replace(tzinfo=pytz.UTC)
    run_time = now - launch_time
    return run_time
    

def hipchat_notify(token, room, message, color='yellow', notify=False,
                   format='text', host='api.hipchat.com'):
    """Send notification to a HipChat room via API version 2
    Parameters
    ----------
    token : str
        HipChat API version 2 compatible token (room or user token)
    room: str
        Name or API ID of the room to notify
    message: str
        Message to send to room
    color: str, optional
        Background color for message, defaults to yellow
        Valid values: yellow, green, red, purple, gray, random
    notify: bool, optional
        Whether message should trigger a user notification, defaults to False
    format: str, optional
        Format of message, defaults to text
        Valid values: text, html
    host: str, optional
        Host to connect to, defaults to api.hipchat.com
    """

    if len(message) > 10000:
        raise ValueError('Message too long')
    if format not in ['text', 'html']:
        raise ValueError("Invalid message format '{0}'".format(format))
    if color not in ['yellow', 'green', 'red', 'purple', 'gray', 'random']:
        raise ValueError("Invalid color {0}".format(color))

    url = "https://{0}/v2/room/{1}/message".format(host, room)
    headers = {'Content-type': 'application/json'}
    headers['Authorization'] = "Bearer " + token
    payload = {
        'message': message,
        'message_format': format,
        'color': color
    }
    r = requests.post(url, data=json.dumps(payload), headers=headers)
    r.raise_for_status()

    
def check_services():
    hostname = socket.gethostname();
    services = ["autoloader","autodownloader","metadata_autoloader","createFFFSH","createFFF",'loadFFF','loadFFFSH',"autoSFTer","createFFF","createFFFSH","queueDriver","loadFFF"]
    command = ['/usr/bin/systemctl','show'] + services
    proc = subprocess.Popen(command, stdout=subprocess.PIPE)
    result = proc.stdout.read()
    lines = result.splitlines()
    status = {}
    for line in lines:
        line = line.decode('utf-8').rstrip()
        if line == "":
            state = current_state
            if current_substate:
                state += "({})".format(current_substate)
            status[current_service] = state
            current_service = current_state = current_substate = None
        elif line.startswith("Id="):
            current_service = line.split("=",1)[1]
        elif line.startswith('ActiveState='):
            current_state = line.split("=",1)[1]
        elif line.startswith('SubState='):
            current_substate = line.split("=",1)[1]
    reported = None
    for service in status:
        logging.info("checking {} ({})".format(service,status[service]))
        if 'inactive' in status[service]:
            message = "systemd service {} on host {} is down. {}".format(service,hostname,suggested_action)
            logging.warning(message)
            hipchat_notify(hipchat_token,hipchat_room_id,message)
            reported = 1
    if reported is None:
        logging.info('Nothing to report')
        
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format='%(asctime)s    %(levelname)s    %(message)s')
    check_services()
    
