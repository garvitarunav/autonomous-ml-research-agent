import urllib.request
import os
data_dir = r"E:\autonomous-ml-research-agent\data"

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
save_path = os.path.join(data_dir, "titanic.csv")

urllib.request.urlretrieve(url, save_path)
print(f"Titanic dataset downloaded at: {save_path}")
