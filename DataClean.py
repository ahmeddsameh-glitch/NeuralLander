import pandas as pd
#  [X_dist, Y_dist, Vel_Y, Vel_X]
# task  : training 70% , normalize on the training data , limit to 1 if bigger , limit to 0 if smaller
class CleanData :

    def __init__(self):

        data = open("try.csv", "r")
        self.raw_text = data.read()
        self.list = []
        self.mins = []
        self.maxs = []

    def split_data(self):

        lines = self.raw_text.split("\n")

        return lines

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
        self.normalization()
        return self.list    
    def get_min_max(self):
        for col_index in range(len(self.list[0])):
            current_min = self.list[0][col_index]
            current_max = self.list[0][col_index]
            for row in self.list:
                current_min = min(current_min,row[col_index])
                current_max = max(current_max,row[col_index])
            self.mins.append(current_min)
            self.maxs.append(current_max)
        print(f"mins : {self.mins}\nmaxs : {self.maxs}")
        
    def normalization(self):
        self.get_min_max()
        for row in self.list:
            for col_index in range(len(row)):
                row[col_index] = (row[col_index] - self.mins[col_index]) / (self.maxs[col_index] - self.mins[col_index])
        self.write_in_file()

    def write_in_file(self, output_filename="cleaned_data.csv"):
            df = pd.DataFrame(self.list, columns=["X_dist", "Y_dist", "Vel_Y", "Vel_X"])
            df.to_csv(output_filename, index=False)

if __name__ == "__main__":

    cleandata = CleanData() 
    list = cleandata.split_lines()
    