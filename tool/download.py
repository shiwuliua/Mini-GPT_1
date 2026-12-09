from urllib.request import urlretrieve

url = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

urlretrieve(url, "../input.txt")

print("Tiny Shakespeare 下载完成！")