# Helper functions for chat analysis
from urlextract import URLExtract
import pandas as pd

extract = URLExtract()

def fetch_stats(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    # number of messages
    num_messages = df.shape[0]

    # total words
    words = []
    for message in df['message']:
        words.extend(message.split())

    # number of media messages
    num_media_messages = df[df['message'] == '<Media omitted>\n'].shape[0]

    # number of links
    links = []
    for message in df['message']:
        links.extend(extract.find_urls(message))

    return num_messages, len(words), num_media_messages, len(links)