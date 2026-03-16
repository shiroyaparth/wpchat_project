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

def most_busy_users(df):

    x = df['user'].value_counts().head()

    df_percent = round((df['user'].value_counts() / df.shape[0]) * 100, 2).reset_index()

    df_percent.rename(columns={'index': 'name', 'user': 'percent'}, inplace=True)

    return x, df_percent

from wordcloud import WordCloud

def create_wordcloud(selected_user, df):

    f = open('stop_hinglish.txt', 'r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>\n']

    def remove_stop_words(message):
        y = []
        for word in message.lower().split():
            if word not in stop_words:
                y.append(word)
        return " ".join(y)

    wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')

    temp['message'] = temp['message'].apply(remove_stop_words)

    df_wc = wc.generate(temp['message'].str.cat(sep=" "))

    return df_wc

from collections import Counter

def most_common_words(selected_user, df):

    f = open('stop_hinglish.txt', 'r')
    stop_words = f.read()

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[temp['message'] != '<Media omitted>\n']

    words = []

    for message in temp['message']:
        for word in message.lower().split():
            if word not in stop_words:
                words.append(word)

    most_common_df = pd.DataFrame(Counter(words).most_common(20))

    return most_common_df

import emoji

def emoji_helper(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emojis = []

    for message in df['message']:
        emojis.extend([c for c in message if c in emoji.EMOJI_DATA])

    emoji_df = pd.DataFrame(Counter(emojis).most_common(len(Counter(emojis))))

    return emoji_df

def monthly_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()

    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))

    timeline['time'] = time

    return timeline


def daily_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    daily_timeline = df.groupby('only_date').count()['message'].reset_index()

    return daily_timeline
def week_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()


def month_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()


def activity_heatmap(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    user_heatmap = df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)

    return user_heatmap

def extract_links(df):
    
    links = []
    
    for message in df['message']:
        urls = extract.find_urls(message)
        for url in urls:
            links.append(url)
    
    return links

from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def sentiment_analysis(df):
    temp = df[df['message'] != '<Media omitted>\n'].copy()
    temp = temp[temp['user'] != 'group_notification']
    
    def get_sentiment(text):
        blob = TextBlob(text)
        if blob.sentiment.polarity > 0:
            return 'Positive'
        elif blob.sentiment.polarity < 0:
            return 'Negative'
        else:
            return 'Neutral'
            
    temp['true_sentiment'] = temp['message'].apply(get_sentiment)
    
    y_true = []
    y_pred = []
    
    try:
        tfidf = TfidfVectorizer(stop_words='english')
        X = tfidf.fit_transform(temp['message'])
        y = temp['true_sentiment']
        
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X, y)
        
        temp['sentiment'] = lr.predict(X)
        y_true = y
        y_pred = temp['sentiment']
    except ValueError:
        temp['sentiment'] = temp['true_sentiment']
        y_true = temp['true_sentiment']
        y_pred = temp['true_sentiment']
        
    df['sentiment'] = 'Neutral'
    df.loc[temp.index, 'sentiment'] = temp['sentiment']
    
    sentiment_counts = temp['sentiment'].value_counts()
    return sentiment_counts, df, y_true, y_pred

def most_positive_user(df):
    pos_df = df[df['sentiment'] == 'Positive']
    if pos_df.empty:
        return "None"
    return pos_df['user'].value_counts().idxmax()


def most_negative_user(df):
    neg_df = df[df['sentiment'] == 'Negative']
    if neg_df.empty:
        return "None"
    return neg_df['user'].value_counts().idxmax()


def sentiment_timeline(df):
    timeline = df.groupby(['year', 'month_num', 'month', 'sentiment']).count()['message'].reset_index()
    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))
    timeline['time'] = time
    return timeline


def evaluate_sentiment_model(y_true, y_pred):
    if len(y_true) == 0 or len(set(y_true)) <= 1:
        return None, 0.0, 0.0, 0.0, 0.0
        
    cm = confusion_matrix(y_true, y_pred, labels=['Positive', 'Negative', 'Neutral'])
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    return cm, acc, prec, rec, f1

from sklearn.neighbors import NearestNeighbors

def message_similarity_knn(df, k=5):
    temp = df[df['message'] != '<Media omitted>\n'].copy()
    temp = temp[temp['user'] != 'group_notification']
    
    if len(temp) < k + 1:
        return []
        
    try:
        tfidf = TfidfVectorizer(stop_words='english', min_df=2)
        X = tfidf.fit_transform(temp['message'])
        
        knn = NearestNeighbors(n_neighbors=k, metric='cosine')
        knn.fit(X)
        
        distances, indices = knn.kneighbors(X)
        
        similar_groups = []
        seen_indices = set()
        
        messages = temp['message'].values
        
        for i, (dist_row, idx_row) in enumerate(zip(distances, indices)):
            if i in seen_indices:
                continue
                
            group = []
            for d, idx in zip(dist_row, idx_row):
                if d < 0.2 and idx not in seen_indices:
                    group.append(messages[idx])
                    seen_indices.add(idx)
                    
            if len(group) > 1:
                similar_groups.append((group[0], len(group)))
                
        similar_groups.sort(key=lambda x: x[1], reverse=True)
        return similar_groups[:5]
    except Exception as e:
        return []