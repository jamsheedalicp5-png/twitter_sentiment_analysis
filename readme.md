This is a project on Sentiment Analysis using fine-tuned BERT on twitter reviews data.

The dataset was downloaded from Kaggle

import kagglehub
os.environ["DISABLE_COLAB_CACHE"] = "true"


# Download latest version
path = kagglehub.dataset_download("jp797498e/twitter-entity-sentiment-analysis",force_download=True, output_dir='/content/')

print("Path to dataset files:", path)

The cleaned data is then saved as a .csv file (cleaned_twitter_training.csv)

Data cleaning is done using SpaCy in the Twitter_Sentiment_Analysis.ipynb.

The cleaned data is then used for model training (in Cleaned_twitter_analysis.ipynb).

The model is a fine-tuned BERT base model on the cleaned data.

The model is then saved and loaded in app.py which is a streamlit based web application. 