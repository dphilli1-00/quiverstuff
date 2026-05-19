#/usr/bin/env
import boto3
import json
import datetime
import pytz
import logging
import requests

alert_cutoff = datetime.timedelta(hours=4)
# hipchat is deprecated
# token is assigned to hipchat user "Notification Daemon" (qsdaemon@gmail.com)
# hipchat_token = 'AexlJhMg2pRTCQH1gMRZwsgzterSLAiMFmid4MFA'
# hipchat_room_id = '3917440'
suggested_action = "Someone should probably take a look.  If you believe this situation is not problematic, you can tag the affected instances with key \"checker\" and value \"ignore\", and I will say nothing further on the subject."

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

def slack_notify(room='#ec2-instance-reports',message='No message?',color='#ffdb0f',emoji=':stopwatch:'):
    message = message.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
    if emoji:
        message = " ".join((emoji,message))
    url = "https://hooks.slack.com/services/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"
    headers = {'Content-type': 'application/json'}
    payload = {
        'color':color,
        'text': message
    }
    r = requests.post(url, data=json.dumps(payload), headers=headers)
    r.raise_for_status()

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

    

def check_instances():
    for direction in ('east','west'):
        for num in ("1","2"):
            region = "-".join(('us',direction,num))
            logging.info("Checking {}".format(region))
            ec2 = boto3.client('ec2',region_name=region)
            response = ec2.describe_instances()
            reservations = response.get('Reservations',[])
            violators = {}
            for res in reservations:
                instances = res.get('Instances',[])
                for instance in instances:

                    id = instance.get('InstanceId','Unknown')
                    instance_type = instance.get('InstanceType')
                    instance_state = instance.get('State','{}').get('Name','Unknown')
                    tags = instance.get('Tags',[])
                    instance_name = ''
                    ignore = ""
                    slackR3WarningHasBeenSent = False
                    for tag in tags:
                        tag_key = tag.get('Key','')
                        tag_value = tag.get('Value','')
                        if tag_key == 'Name':
                            instance_name = tag_value
                        if tag_key.lower() == 'checker':
                            if tag_value.lower() == 'ignore':
                               ignore = "yep"
                        # look if this instance has triggered a warning already:
                        if tag_key == 'slackR3WarningHasBeenSent':
                            slackR3WarningHasBeenSent = True
                    if ('QS-DC' in instance_name):
                        logging.info("I do not report on QS-DC instances like {} in {}".format(id,region))
                        continue
                    if (ignore):
                        logging.info("I have been instructed to ignore {} in {}.".format(id,region))
                        continue
                    key_name = instance.get('KeyName','')
                    if 'QSAD' in key_name:
                        logging.info("Instance {} in {} has a keyname containing QSAD so probably OK?".format(id,region))
                        continue;
                    if instance_state == 'Unknown':
                        logging.warning("I can't get an instance state for {} in {}, which is worrying.".format(id,region))
                    # check if someone is running an instance of generation "r3".
                    # If people have pulled from DataPipeline recently, everyone should be running r4.* instances.
                    # Do this check even if an instance is terminated or in a different state, but do keep track of them by adding an extra tag, so the warning will only appear once.
                    if 'r3' in instance_type:
                        if not slackR3WarningHasBeenSent:
                            logging.info("Instance {} in {} is running on an outdated r3 instance type. Should alert the user to upgrade to r4.".format(id,region))
                            # create a tag so the warning will only be given once.
                            ec2.create_tags(Resources=[id], Tags=[{ 'Key': 'slackR3WarningHasBeenSent', 'Value': 'yes', }])
                            slackMsg = "Instance {} in {} is running on an outdated r3 instance type. Should alert the user to upgrade to r4.".format(id,region)
                            slack_notify(message=slackMsg,emoji=':calendar:')
                    
                    if instance_state != 'running':
                        continue
                    
                    run_time = get_run_time(instance)
                    logging.warning(run_time)
                    logging.warning(alert_cutoff)
                    if run_time > alert_cutoff:
                        violators[id] = run_time.total_seconds()/3600
                    else:
                        logging.info("Instance {} ({}) is a mere stripling of age {:.2f} hours.".format(id,region,run_time.total_seconds()/3600))

            if len(violators) > 0:
                instance_count = len(violators)
                min_time = min(violators.values())
                max_time = max(violators.values())
                if instance_count == 1:
                    msg = "Warning: A single {} EC2 instance has been running for {:.2f} hours. {}".format(region,min_time,suggested_action)
                elif min_time == max_time:
                    msg = "Warning: {} EC2 instances have been running for {:.2f} hours. {}".format(region,min_time,suggested_action)
                else:
                    msg = "Warning: {} {} EC2 instances have been running for between {:.2f} and {:.2f} hours. {}".format(instance_count,region,min(violators.values()),max(violators.values()),suggested_action)

                slack_notify(message = msg)
                logging.info(msg)
            else:
                logging.info("No problematic instances found in {}.".format(region))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format='%(asctime)s    %(levelname)s    %(message)s')
    check_instances()
    
