import re

import numpy as np

import clean_final
import naive_bayes

def predict_all(filename):
    """
    Make predictions for the data in filename
    """
    # read the file containing the test data
    # you do not need to use the "csv" package like we are using
    # (e.g. you may use numpy, pandas, etc)
    data = clean_final.extract_data(filename)
    df = clean_final.clean_data(data)

    nb, vocab = get_nb()

    X_test = convert_X_to_nb_format(df, vocab)

    predictions = nb.predict(X_test)

    inv_label_mapping = {0: "Sushi", 1: "Shawarma", 2: "Pizza"}
    mapped_predictions = [inv_label_mapping[pred] for pred in predictions]

    return mapped_predictions

def get_vocab(df):
    vocab_set = set()
    for text in df['Q5']:
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        words = text.split()
        vocab_set.update(words)
    return sorted(list(vocab_set))

def convert_X_to_nb_format(df, vocab):
    extra_cols = [
        'Week day lunch', 'Week day dinner', 'Weekend lunch', 'Weekend dinner',
        'At a party', 'Late night snack', 'Parents', 'Siblings', 'Friends', 'Teachers',
        'Strangers', 'Alcohol', 'Green Tea', 'Other', 'Sake', 'Soft drink',
        'Soup', 'Tea', 'Water', 'A little (mild)', 'A lot (hot)',
        'A moderate amount (medium)', 'I will have some of this food item with my hot sauce'
    ]

    X = np.zeros((len(df), len(vocab)))

    word_to_index = {word: i for i, word in enumerate(vocab)}

    for i, row in df.iterrows():
        review = str(row['Q5']).lower()
        review = re.sub(r'[^\w\s]', '', review)

        words = review.split()
        for word in words:
            if word in word_to_index:
                X[i, word_to_index[word]] = 1

    for col in extra_cols:
        if col not in df.columns:
            df[col] = 0

    extra_features = df[extra_cols].to_numpy()

    X = np.hstack((X, extra_features))

    return X

def map_t_to_number(df):
    label_mapping = {"Sushi": 0, "Shawarma": 1, "Pizza": 2}
    t = df["Label"].map(label_mapping).to_numpy(dtype=int)

    return t

def get_nb(filename = "cleaned_data_combined_modified.csv"):
    data = clean_final.extract_data(filename)
    df = clean_final.clean_data(data)

    vocab = get_vocab(df)

    X_train, t_train = convert_X_to_nb_format(df, vocab), map_t_to_number(df)

    nb = naive_bayes.NaiveBayes(alpha = 2, beta = 4)
    nb.fit(X_train, t_train)

    return nb, vocab

