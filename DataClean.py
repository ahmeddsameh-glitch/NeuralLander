import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

#  [X_dist, Y_dist, Vel_Y, Vel_X]
# task  : training 70% , normalize on the training data , limit to 1 if bigger , limit to 0 if smaller
# min/max are learned from the training data only, then applied to all three sets
COLUMNS = ["X_dist", "Y_dist", "Vel_Y", "Vel_X"]


class CleanData:

    def __init__(self, filename="ce889_dataCollection.csv"):
        # the CSV is only read when split_lines() is called, so playing with saved weights doesn't load it
        self.filename = filename
        self.mins = []
        self.maxs = []
        self.train_data = []
        self.val_data = []
        self.test_data = []
        self.seed = 42
        # seed used by shuffle_list (NeuralNetHolder shuffles train_data every epoch)
        random.seed(self.seed)

    def shuffle_list(self, data_list):
        random.shuffle(data_list)

    def load_and_clean(self):
        # read the CSV; there is no header row, so we give the column names ourselves
        df = pd.read_csv(self.filename, header=None, names=COLUMNS, skip_blank_lines=True)
        # any value that is not a number (text, broken lines) becomes NaN
        df = df.apply(pd.to_numeric, errors="coerce")
        # inf / -inf also count as bad values
        df = df.replace([np.inf, -np.inf], np.nan)
        # drop rows with any bad value (this also drops rows that had fewer than 4 numbers)
        df = df.dropna()
        # drop duplicate rows, compared as numbers (so "1.0" and "1" are the same)
        df = df.drop_duplicates()
        print(f"clean rows : {len(df)}")
        return df

    # kept the same name so NeuralNetHolder doesn't need to change
    def split_lines(self):
        df = self.load_and_clean()
        train_df, val_df, test_df = self.split_dataset(df)
        # min/max should be on training data only , normalization to all
        self.normalization(train_df, val_df, test_df)
        return self.train_data, self.val_data, self.test_data

    def split_dataset(self, df):
        # 70% training, then split the remaining 30% in half -> 15% validation, 15% testing
        # shuffle=True mixes the rows first; random_state makes the split the same on every run
        train_df, temp_df = train_test_split(df, train_size=0.70, shuffle=True, random_state=self.seed)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, shuffle=True, random_state=self.seed)
        return train_df, val_df, test_df

    def normalization(self, train_df, val_df, test_df):
        # fit = learn min and max of each column from the training data only
        # clip=True = values outside the training range are limited to 0..1 (only val/test can go outside)
        scaler = MinMaxScaler(clip=True)
        scaler.fit(train_df)

        # keep mins/maxs as plain lists: NeuralNetHolder saves them with the weights and
        # normalize_value / denormalize use them during the game
        self.mins = scaler.data_min_.tolist()
        self.maxs = scaler.data_max_.tolist()
        print(f"mins : {self.mins}\nmaxs : {self.maxs}")

        # transform = apply (val - min) / (max - min); .tolist() gives normal Python lists
        # so the training loop and random.shuffle work on them like before
        self.train_data = scaler.transform(train_df).tolist()
        self.val_data = scaler.transform(val_df).tolist()
        self.test_data = scaler.transform(test_df).tolist()

        self.write_in_file()

    # used by NeuralNetHolder.predict() on single live values every frame;
    # plain Python is faster than the scaler for one number at a time
    def normalize_value(self, val, col_index, clip=True):
        col_range = self.maxs[col_index] - self.mins[col_index]
        # a column with a constant value would divide by zero
        if col_range == 0:
            return 0.0
        norm_val = (val - self.mins[col_index]) / col_range
        if clip:
            norm_val = min(max(norm_val, 0.0), 1.0)
        return norm_val

    def denormalize(self, normalized_val, col_index):
        return normalized_val * (self.maxs[col_index] - self.mins[col_index]) + self.mins[col_index]

    def save_csv(self, filename, dataset):
        pd.DataFrame(dataset, columns=COLUMNS).to_csv(filename, index=False)

    def write_in_file(self):
        self.save_csv("train_data.csv", self.train_data)
        self.save_csv("val_data.csv", self.val_data)
        self.save_csv("test_data.csv", self.test_data)
