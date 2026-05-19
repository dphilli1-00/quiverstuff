import requests
import json

slack_token = 'xoxb-515110170672-4018640297142-jf5dEgZHC7r0tldrCMLUdbYB'
slack_channel = '#db-management'
slack_icon_emoji = ':see_no_evil:'
slack_user_name = 'Double Images Monitor'


def post_message_to_slack(text, blocks = None):
    return requests.post('https://slack.com/api/chat.postMessage', {
        'token': slack_token,
        'channel': slack_channel,
        'text': text,
        'icon_emoji': slack_icon_emoji,
        'username': slack_user_name,
        'blocks': json.dumps(blocks) if blocks else None
    }).json()


slack_info = 'Unable to load: 2022-04-07_14_48_28_716-FireflyFour-2g.json'

a = post_message_to_slack(slack_info)
b=2