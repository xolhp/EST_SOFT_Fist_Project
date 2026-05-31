import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'  # Windows의 경우 'Malgun Gothic', macOS는 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터셋
df = pd.read_csv(r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\03.시환님데이터\merged_data_f.csv')

# 숫자형 컬럼만 추출
df_numeric = df[['Total_scaled','요일','휴일여부','평균 풍속(m/s)_scaled','평균기온(°C)_scaled','월','일강수량(mm)_scaled','배송년월일_scaled']]

# VIF 계산
X = add_constant(df_numeric)

vif_data = pd.DataFrame()
vif_data["변수명"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

# 상수항 제외한 결과만 사용
vif_filtered = vif_data[vif_data["변수명"] != "const"]

# VIF 전체 리스트 출력 (정렬)
vif_sorted = vif_filtered.sort_values(by="VIF", ascending=False)
print("[📌 전체 변수의 VIF 값 (내림차순 정렬)]")

# 조건별 출력
print("\n✅ VIF <= 5 (문제 없음)")
for idx, row in vif_sorted.iterrows():
    if row['VIF'] <= 5:
        print(f"- {row['변수명']}: VIF = {row['VIF']:.2f}")

print("\n⚠️ 5 < VIF <= 10 (주의 필요)")
for idx, row in vif_sorted.iterrows():
    if 5 < row['VIF'] <= 10:
        print(f"- {row['변수명']}: VIF = {row['VIF']:.2f}")

print("\n❌ VIF > 10 (다중공선성 심각)")
for idx, row in vif_sorted.iterrows():
    if row['VIF'] > 10:
        print(f"- {row['변수명']}: VIF = {row['VIF']:.2f}")

# CSV 저장
vif_sorted.to_csv(r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\각종결과값\vif_결과_0409218.csv', index=False, encoding='utf-8-sig')
print("\n✅ VIF 결과가 'vif_결과.csv'로 저장되었습니다.")