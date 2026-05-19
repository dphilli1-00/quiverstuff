import os
import logging
import requests
import json
import boto3
logging.basicConfig(level=logging.INFO,format='%(process)s %(asctime)s %(levelname)s %(message)s')

def launch_new_ping_recipient():
    """Create a new ping recipient using launch template PingTargetAndConfigServer
    """
    ec2 = boto3.resource('ec2')
    eip_allocation_id = 'eipalloc-76e01949'
    elastic_ip = ec2.VpcAddress(eip_allocation_id)
    public_ip = elastic_ip.public_ip
    # is there an instance using this IP? There shouldn't be, but if there is, don't create another.
    existing_instance_id = elastic_ip.instance_id
    if existing_instance_id:
#        logging.info("Existing instance but I don't care...")
        raise Exception("There is an existing instance {} using the elastic IP {}; I won't create another.".format(existing_instance_id,eip_allocation_id))
    launch_template = {
        'LaunchTemplateName': 'PingTargetAndConfigServer',
    }
    instances = ec2.create_instances(LaunchTemplate=launch_template,MinCount=1,MaxCount=1,Monitoring={'Enabled':False})
    if not len(instances) == 1:
        raise Exception("Expected 1 instance to be created, but {} were returned.  I quit.".format(len(instance)))
    # change instance name
    instance = instances[0]
    tags = [{'Key' : 'Name',
           'Value' : "DO NOT DELETE (ping target to keep tunnel open)"}]
    tag = instance.create_tags(Tags=tags)
    response = elastic_ip.associate(InstanceId=instance.instance_id)
    returned_instance_id = response.get("InstanceId","")
    assert (returned_instance_id == instance.id),"Attempt to associate elastic IP {} with instance {} returned another instance_id ({}), which is weird. I quit.".format(eip_allocation_id,instance.instance_id,returned_instance_id)
#    assert (returned_instance_id == instance.id),"Attempt to associate elastic IP {} with instance {} returned another instance_id ({}), which is weird. I quit.".format(eip_allocation_id,instance.instance_id,returned_instance_id)
    logging.info("New instance {} created.".format(instance.instance_id))
    logging.info("I'll give it 2 minutes to come up before testing it...")
    time.sleep(120)
    instance_ip = instance.public_ip_address
    logging.info("OK, let's see if it works...")
    logging.info("Public IP is {}".format(instance_ip))
    config_url = "http://{}/qsmysql_config.json".format(instance_ip)
    logging.info("getting {}".format(config_url))
    config_json = urllib.request.urlopen(config_url).read()
    if config_json:
        logging.info("Got json {} from new instance. I'm happy.".format(config_json))
        return True
    else:
        raise Exception("No JSON returned from newly-created instance {}.".format(instance.instance_id))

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

def complain(instance_name):
    ip = ips[instance_name]
    failure_count = failures[ip]
    message = "Warning: Ping to EC2 instance {} ({}) has failed {} consecutive times, which is worrying.  I will reset the failure counter, but if it happens again I'll let you know.".format(ip,instance_name,failures[ip])
    logging.warning("Sending slack message...")
    slack_notify(message=message,emoji=':black_circle:')
    failures[ip] = 0

ips = {'tunnel_ip1' : '34.197.0.131',
       'tunnel_ip2' : '52.201.51.123',
       'instance_private_ip' : '172.31.53.252',
       # note: instanc_public_ip is an allocated ec2 elastic ip
       'instance_public_ip' : '54.84.62.45'}
failures = {}
report_after = 49
restart_after = 10

while True:
    for name,ip in ips.items():
        response = os.system("ping -c 3 " + ip)
        if response:
            message = 'DOWN'
            failures[ip] = failures.get(ip,0) + 1
            if failures[ip] > report_after:
                complain(name)
            else:
                logging.warning("{} is down; {} of {} before reporting...".format(name,failures[ip],report_after))
                if failures[ip] > restart_after:
                    logging.warning("{} failures; attempting restart.")
                    try:
                        launch_new_ping_recipient()
                    except Exception as e:
                        logging.warning("Attempted restart, but it was unsuccessful.")
                        print(e)
        else:
            message = 'UP'
            failures[ip] = 0
        logging.info("{} {} {} {}".format(name,ip,response,message))
