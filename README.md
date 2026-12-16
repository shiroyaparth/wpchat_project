# WhatsApp Chat Analyzer

A Streamlit-based web application that analyzes exported WhatsApp chat data and generates meaningful insights through statistical analysis, natural language processing (NLP), and interactive visualizations.

The application enables users to explore communication patterns, user activity, message trends, word frequency, emoji usage, and chat statistics using a simple web interface.

---

## Features

### Chat Statistics

* Total messages
* Total words
* Media messages shared
* Links shared

### User Analysis

* Most active participants
* Individual user statistics
* User-wise message distribution

### Activity Analysis

* Daily activity timeline
* Monthly activity timeline
* Most active days
* Most active months
* Weekly activity analysis
* Hourly activity heatmap

### Text Analysis

* Most common words
* Stop-word filtering
* Word cloud generation

### Emoji Analysis

* Most frequently used emojis
* Emoji usage distribution

---

## Technical Implementation

The application follows the workflow below:

```text
WhatsApp Chat Export (.txt)
            │
            ▼
Message Parsing
            │
            ▼
Data Preprocessing
            │
            ▼
Feature Extraction
            │
            ▼
Statistical Analysis
            │
            ▼
Data Visualization
            │
            ▼
Interactive Streamlit Dashboard
```

---

## Tech Stack

| Category             | Technology            |
| -------------------- | --------------------- |
| Programming Language | Python                |
| Framework            | Streamlit             |
| Data Processing      | Pandas                |
| Data Visualization   | Matplotlib, Seaborn   |
| Text Processing      | Regular Expressions   |
| NLP                  | WordCloud             |
| Utilities            | Emoji, URL Extraction |

---

## Project Structure

```text
whatsapp-chat-analyzer/
│
├── app.py                  # Main Streamlit application
├── helper.py               # Analysis functions
├── preprocessor.py         # Chat preprocessing
├── stop_hinglish.txt       # Stop words
├── requirements.txt
├── README.md
│
├── assets/
│   └── screenshots/
│
└── sample_chat.txt
```

> Update the project structure if your filenames are different.

---

## Installation

### Clone the repository

```bash
git clone https://github.com/your-username/whatsapp-chat-analyzer.git

cd whatsapp-chat-analyzer
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

---

## Usage

1. Export a WhatsApp chat **without media**.
2. Launch the application.
3. Upload the exported `.txt` file.
4. Select either:

   * Overall Analysis
   * Individual User Analysis
5. Explore the generated statistics and visualizations.

---

## Screenshots

Add screenshots of the application here.

Example:

```text
Home Dashboard

Overall Analysis

User Analysis

Word Cloud

Activity Heatmap

Emoji Analysis
```

---

## Concepts Demonstrated

This project demonstrates practical implementation of:

* Data Cleaning
* Text Preprocessing
* Regular Expressions
* Exploratory Data Analysis (EDA)
* Data Visualization
* Natural Language Processing (NLP)
* Interactive Dashboard Development
* Streamlit Application Development

---

## Limitations

* Supports exported WhatsApp chat files only.
* Media content is not analyzed.
* Analysis depends on the standard WhatsApp export format.
* Deleted messages and recalled media cannot be recovered.

---

## License

This project is licensed under the MIT License.

## Our Collaboration

This project is built with teamwork and collaboration.

Contributors:
- parth
- manav

