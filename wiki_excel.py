import pandas as pd

# 파일에서 데이터 읽기
df = pd.read_csv("./wiki_result.txt", sep=" ", header=None)

# 엑셀 파일로 저장
df.to_excel("vl4.xlsx", index=False, header=["token len", "total load", "load hit", "load miss", "hit ratio"])