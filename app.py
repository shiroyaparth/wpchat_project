# Main Streamlit application file

import streamlit as st
import preprocessor,helper
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

st.sidebar.title("Whatsapp Chat Analyzer")

uploaded_file = st.sidebar.file_uploader("Choose a file")

if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    data = bytes_data.decode("utf-8")
    df = preprocessor.preprocess(data)

    # fetch unique users
    user_list = df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')

    user_list.sort()
    user_list.insert(0,"Overall")

    selected_user = st.sidebar.selectbox("Show analysis wrt",user_list)

    # -------------------------------
    # 🔗 Enhanced Links Explorer
    # -------------------------------
    st.markdown("---")
    st.title("🔗 Shared Links Explorer")

    links = helper.extract_links(df)

    if links:
        link_df = pd.DataFrame(links, columns=["Link"])

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Links Found", len(links))

        with col2:
            csv = link_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download Links CSV",
                csv,
                "chat_links.csv",
                "text/csv"
            )

        st.subheader("All Shared Links")

        for link in links:
            st.markdown(f"🔗 [{link}]({link})")

    else:
        st.info("No links found in this chat.")

    # -------------------------------
    # 📂 Media Messages Explorer
    # -------------------------------
    st.markdown("---")
    st.title("📂 Media Messages Explorer")

    media_df = df[df['message'].str.contains("media omitted", case=False, na=False)]

    if not media_df.empty:

        st.metric("Total Media Messages", media_df.shape[0])

        st.subheader("Media Messages List")

        for index, row in media_df.iterrows():
            st.write(
                f"📅 {row['date']} | 👤 {row['user']} | 📎 Media File Shared"
            )

    else:
        st.info("No media messages detected.")

    # -------------------------------
    # 🖼 Optional Media Preview
    # -------------------------------
    st.markdown("---")
    st.title("🖼 Media Preview (Optional)")

    uploaded_media = st.file_uploader(
        "Upload an image/video shared in chat",
        type=["jpg","jpeg","png","mp4"]
    )

    if uploaded_media is not None:

        if uploaded_media.type.startswith("image"):
            st.image(uploaded_media)

        elif uploaded_media.type.startswith("video"):
            st.video(uploaded_media)


    if st.sidebar.button("Show Analysis"):

        # Stats Area
        num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user,df)

        st.title("Top Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.header("Total Messages")
            st.title(num_messages)

        with col2:
            st.header("Total Words")
            st.title(words)

        with col3:
            st.header("Media Shared")
            st.title(num_media_messages)

        with col4:
            st.header("Links Shared")
            st.title(num_links)

        # Monthly timeline
        st.title("Monthly Timeline")
        timeline = helper.monthly_timeline(selected_user,df)

        fig,ax = plt.subplots()
        ax.plot(timeline['time'], timeline['message'],color='green')

        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # Daily timeline
        st.title("Daily Timeline")

        daily_timeline = helper.daily_timeline(selected_user, df)

        fig, ax = plt.subplots()

        ax.plot(daily_timeline['only_date'], daily_timeline['message'], color='black')

        plt.xticks(rotation='vertical')
        st.pyplot(fig)

        # Activity map
        st.title('Activity Map')

        col1,col2 = st.columns(2)

        with col1:
            st.header("Most busy day")

            busy_day = helper.week_activity_map(selected_user,df)

            fig,ax = plt.subplots()

            ax.bar(busy_day.index,busy_day.values,color='purple')

            plt.xticks(rotation='vertical')

            st.pyplot(fig)

        with col2:
            st.header("Most busy month")

            busy_month = helper.month_activity_map(selected_user, df)

            fig, ax = plt.subplots()

            ax.bar(busy_month.index, busy_month.values,color='orange')

            plt.xticks(rotation='vertical')

            st.pyplot(fig)

        st.title("Weekly Activity Map")

        user_heatmap = helper.activity_heatmap(selected_user,df)

        fig,ax = plt.subplots()

        ax = sns.heatmap(user_heatmap)

        st.pyplot(fig)

        # Most busy users
        if selected_user == 'Overall':

            st.title('Most Busy Users')

            x,new_df = helper.most_busy_users(df)

            fig, ax = plt.subplots()

            col1, col2 = st.columns(2)

            with col1:
                ax.bar(x.index, x.values,color='red')
                plt.xticks(rotation='vertical')
                st.pyplot(fig)

            with col2:
                st.dataframe(new_df)

        # WordCloud
        st.title("Wordcloud")

        df_wc = helper.create_wordcloud(selected_user,df)

        fig,ax = plt.subplots()

        ax.imshow(df_wc)

        st.pyplot(fig)

        # Most common words
        most_common_df = helper.most_common_words(selected_user,df)

        fig,ax = plt.subplots()

        ax.barh(most_common_df[0],most_common_df[1])

        plt.xticks(rotation='vertical')

        st.title('Most common words')

        st.pyplot(fig)

        # Emoji analysis
        emoji_df = helper.emoji_helper(selected_user,df)

        st.title("Emoji Analysis")

        col1,col2 = st.columns(2)

        with col1:
            st.dataframe(emoji_df)

        with col2:

            fig,ax = plt.subplots()

            ax.pie(
                emoji_df[1].head(),
                labels=emoji_df[0].head(),
                autopct="%0.2f"
            )

            st.pyplot(fig)

        # -------------------------------
        # 🤖 Machine Learning Insights
        # -------------------------------
        st.markdown("---")

        st.title("Machine Learning Insights")

        ml_df = df if selected_user == 'Overall' else df[df['user'] == selected_user]

        st.header("1. Sentiment Analysis (Logistic Regression)")

        sentiment_counts, ml_df, y_true, y_pred = helper.sentiment_analysis(ml_df)

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Sentiment Distribution")

            st.dataframe(sentiment_counts)

            st.text(f"Most Positive User: {helper.most_positive_user(ml_df)}")

            st.text(f"Most Negative User: {helper.most_negative_user(ml_df)}")

        with col2:

            st.subheader("Sentiment Pie Chart")

            fig, ax = plt.subplots()

            ax.pie(
                sentiment_counts.values,
                labels=sentiment_counts.index,
                autopct="%0.2f"
            )

            st.pyplot(fig)

        st.subheader("Sentiment Timeline")

        sent_timeline = helper.sentiment_timeline(ml_df)

        fig, ax = plt.subplots()

        for sentiment in sent_timeline['sentiment'].unique():

            curr = sent_timeline[sent_timeline['sentiment'] == sentiment]

            ax.plot(curr['time'], curr['message'], label=sentiment)

        plt.xticks(rotation='vertical')

        ax.legend()

        st.pyplot(fig)

        # Model Evaluation
        st.header("2. Model Evaluation")

        cm, acc, prec, rec, f1 = helper.evaluate_sentiment_model(y_true, y_pred)

        if cm is not None:

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{acc:.2f}")

            col2.metric("Precision", f"{prec:.2f}")

            col3.metric("Recall", f"{rec:.2f}")

            col4.metric("F1 Score", f"{f1:.2f}")

            st.subheader("Confusion Matrix")

            fig, ax = plt.subplots()

            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Oranges',
                ax=ax
            )

            st.pyplot(fig)

        else:
            st.info("Not enough data to evaluate the model.")

        # KNN Similarity
        st.header("3. KNN Message Similarity")

        similar_groups = helper.message_similarity_knn(ml_df, k=5)

        if similar_groups:

            for pattern, count in similar_groups:

                st.info(f"Pattern found {count} times: \"{pattern}\"")

        else:

            st.info("No significant message patterns found.")
        
