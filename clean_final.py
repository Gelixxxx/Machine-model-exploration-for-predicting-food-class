import re
import pandas as pd


def extract_data(file_name="cleaned_data_combined_modified.csv"):
    pd.set_option('display.max_columns', None)
    df = pd.read_csv(file_name)
    return df

def clean_data(df):
    def convert_dates_to_nums(df):
        month_map = {
            'Jan': '1',
            'Feb': '2',
            'Mar': '3',
            'Apr': '4',
            'May': '5',
            'Jun': '6',
            'Jul': '7',
            'Aug': '8',
            'Sep': '9',
            'Oct': '10',
            'Nov': '11',
            'Dec': '12'
        }

        def convert_date_format(date_str):
            if isinstance(date_str, str) and '-' in date_str:
                try:
                    day, month_abbr = date_str.split('-')
                    month_num = month_map.get(month_abbr, month_abbr)
                    return f"{int(month_num)}-{int(day)}"
                except ValueError:
                    return date_str
            return date_str

        df['Q2: How many ingredients would you expect this food item to contain?'] = df[
            'Q2: How many ingredients would you expect this food item to contain?'].apply(convert_date_format)

    def rename_cols(df):
        df.rename(
            columns={
                df.columns[0]: 'ID',
                df.columns[1]: 'Q1',
                df.columns[2]: 'Q2',
                df.columns[3]: 'Q3',
                df.columns[4]: 'Q4',
                df.columns[5]: 'Q5',
                df.columns[6]: 'Q6',
                df.columns[7]: 'Q7',
                df.columns[8]: 'Q8',
            },
            inplace=True)

    def extract_number(cell):
        cell = str(cell)

        matches = re.findall(r'(\d+(?:\.\d+)?)', cell)
        numbers = [float(num) for num in matches]

        if numbers:
            return sum(numbers) / len(numbers)
        else:
            number_words = {
                "zero": 0,
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
                "eleven": 11,
                "twelve": 12,
                "thirteen": 13,
                "fourteen": 14,
                "fifteen": 15,
                "sixteen": 16,
                "seventeen": 17,
                "eighteen": 18,
                "nineteen": 19,
                "twenty": 20
            }

            pattern = r'\b(' + '|'.join(number_words.keys()) + r')\b'
            match_word = re.search(pattern, cell, flags=re.IGNORECASE)

            if match_word:
                word = match_word.group(1).lower()
                return float(number_words[word])

            else:
                comma_num = cell.count(',')

                if comma_num:
                    return comma_num + 1

                else:
                    return None

    def clean_Q2(df):
        df["Q2_cleaned"] = df["Q2"].apply(extract_number)
        df["Q2_cleaned"] = df.groupby("Label")["Q2_cleaned"].transform(lambda x: x.fillna(x.mean()))

    def encode_Q3(df):
        categories = [
            "Week day lunch",
            "Week day dinner",
            "Weekend lunch",
            "Weekend dinner",
            "At a party",
            "Late night snack"
        ]

        for cat in categories:
            df[cat] = df['Q3'].apply(
                lambda x: 1 if isinstance(x, str) and cat in [ans.strip() for ans in x.split(',')] else 0
            )

    def clean_Q4(df):
        df["Q4_cleaned"] = df["Q4"].apply(extract_number)
        df["Q4_cleaned"] = df.groupby("Label")["Q4_cleaned"].transform(lambda x: x.fillna(x.mean()))

    def categorize_Q6(df):
        categories = {
            "Soft drink": ["coke", "pop", "pepsi", "7up", "root beer", "soda",
                           "fanta", "cola", "soda", "soft drink"],
            "Alcohol": ['beer', 'wine', 'cocktail', 'alcohol'],
            "Green Tea": ['green tea'],
            "Tea": ['tea'],
            "Water": ['water'],
            "Soup": ['miso', 'soup'],
            "Sake": ["sake"],
            "Other": []
        }

        def to_lowercase(data):
            if isinstance(data, str):
                data = data.lower()
                data = re.sub(r'[^\w\s]', '', data)
            return data

        def categorize(data):
            if isinstance(data, str):
                data = to_lowercase(data)
                for category, keywords in categories.items():
                    if any(keyword in data for keyword in keywords):
                        return category
            return 'Other'

        df["Q6_cleaned"] = df["Q6"].apply(categorize)

    def encode_Q7(df):
        categories_q7 = ["Parents", "Siblings", "Friends", "Teachers", "Strangers"]
        for cat in categories_q7:
            df[cat] = df['Q7'].apply(
                lambda x: 1 if isinstance(x, str) and cat in [ans.strip() for ans in x.split(',')] else 0
            )

    convert_dates_to_nums(df)

    rename_cols(df)

    clean_Q2(df)
    encode_Q3(df)
    clean_Q4(df)
    categorize_Q6(df)
    encode_Q7(df)

    df.drop(columns=[df.columns[0], 'Q2', 'Q3', 'Q4', 'Q6', 'Q7'], inplace=True)

    df_encoded = pd.get_dummies(df, columns = ['Q6_cleaned', 'Q8'], dtype = int, prefix = '', prefix_sep='')
    return df_encoded

if __name__ == "__main__":
    df = extract_data()
    df_new = clean_data(df)

    print(df_new.head())
