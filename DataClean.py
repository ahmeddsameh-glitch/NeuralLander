import random
#  [X_dist, Y_dist, Vel_Y, Vel_X]
# task  : training 70% , normalize on the training data , limit to 1 if bigger , limit to 0 if smaller
# the thing is we need to do the normalize only 
class CleanData :

    def __init__(self):

        data = open("ce889_dataCollection.csv", "r")
        self.raw_text = data.read()
        self.list = []
        self.mins = []
        self.maxs = []
        self.train_data  = []
        self.val_data = []
        self.test_data = []
        random.seed(42)
    # split the raw text to lines
    def shuffle_list(self, data_list):
        random.shuffle(data_list)

    def split_data(self):
        lines = self.raw_text.split("\n")
        return lines
    # split the lines to line by line,use also the numbers itself 
    def split_lines(self):
        lines = self.split_data()
        unique_lines = set()
        #clean data
        for line in lines:
            # if there is whitespaces remove it
            line = line.strip()
            # check duplicates
            if line in unique_lines:
                continue
            unique_lines.add(line)  
            # split the line to numbers then put them in vector
            row_part = line.split(",")
            # from the observation the data is 4 vectors, so if not 4 ignore it
            if len(row_part) != 4:
                continue
            float_row = []
            try:  
                for num in row_part:
                    float_row.append(float(num))
                self.list.append(float_row)
            except ValueError:
                    continue
        self.split_dataset()
        # min/max should be on training data only , normalization to all 
        self.normalization()
        return self.train_data , self.val_data , self.test_data
        
    def split_dataset(self):
        # Shuffle the data randomly so training/val/test get a mixed distribution
        self.shuffle_list(self.list)
        total_rows = len(self.list)
        percentage_train_data = int(total_rows * 0.70)
        percentage_val_data = int(total_rows * 0.85)
        # split is 70% for training data , 15% for validation data, 15% for testing data
        self.train_data = self.list[:percentage_train_data]
        self.val_data =  self.list[percentage_train_data:percentage_val_data]
        self.test_data = self.list[percentage_val_data:]

    def get_min_max(self):
        for col_index in range(len(self.train_data[0])):
            current_min = self.train_data[0][col_index]
            current_max = self.train_data[0][col_index]
            for row in self.train_data:
                current_min = min(current_min,row[col_index])
                current_max = max(current_max,row[col_index])
            self.mins.append(current_min)
            self.maxs.append(current_max)
        print(f"mins : {self.mins}\nmaxs : {self.maxs}")
        
    def normalize_value(self,val,col_index,clip=True):
        # in normalization training data gonna be treated different than validation and testing data cause they are unseen data
        norm_val = (val - self.mins[col_index]) / (self.maxs[col_index] - self.mins[col_index])
        if clip:
            if norm_val > 1.0:
                norm_val = 1.0
            elif norm_val < 0.0:
                norm_val = 0.0
        return norm_val
        
    def denormalize(self, normalized_val, col_index):
       return normalized_val * (self.maxs[col_index] - self.mins[col_index]) + self.mins[col_index]
    
    def normalization(self):
        self.get_min_max()
        for row in self.train_data:
            for col_index in range(len(row)):
                row[col_index] = self.normalize_value(row[col_index], col_index, clip=False)

        for row in self.val_data:
            for col_index in range(len(row)):
                row[col_index] = self.normalize_value(row[col_index], col_index, clip=True)

        for row in self.test_data:
            for col_index in range(len(row)):
                row[col_index] = self.normalize_value(row[col_index], col_index, clip=True)

        self.write_in_file()

    def save_csv(self, filename, dataset):
        lines = ["X_dist,Y_dist,Vel_Y,Vel_X"]
        for row in dataset:
            lines.append(",".join(str(val) for val in row))
        with open(filename, "w") as f:
            f.write("\n".join(lines))
    
    def write_in_file(self):
        self.save_csv("train_data.csv", self.train_data)
        self.save_csv("val_data.csv", self.val_data)
        self.save_csv("test_data.csv", self.test_data)