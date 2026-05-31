import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터 불러오기
total_data = pd.read_csv(r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\03.시환님데이터\merged_data_f.csv')
df=pd.DataFrame(total_data)

categorical_cols = ['요일','월','지역명']
encoder = OneHotEncoder(sparse_output=False)
encoded = encoder.fit_transform(df[categorical_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))

df_y= df['배송비율']
df_X = pd.concat([df[['휴일여부','일강수량(mm)_scaled','배송년월일_scaled']], encoded_df], axis=1)

# ✅ 상관계수 계산 함수
def get_corr_series(df_x, y, method):
    return df_x.corrwith(y, method=method)

# df_X를 기준으로 상관계수 계산
corr_pearson = get_corr_series(df_X, df_y, method='pearson').sort_values(key=abs, ascending=False)
corr_spearman = get_corr_series(df_X, df_y, method='spearman').sort_values(key=abs, ascending=False)
corr_kendall = get_corr_series(df_X, df_y, method='kendall').sort_values(key=abs, ascending=False)

# ✅ 히트맵용 데이터프레임
corr_matrix = pd.DataFrame({
    '피어슨': corr_pearson,
    '스피어만': corr_spearman,
    '켄달': corr_kendall
})

# ✅ 시각화 (막대그래프 + 히트맵)
fig, axes = plt.subplots(2, 2, figsize=(20, 12))

# 막대그래프
sns.barplot(x=corr_pearson.values, y=corr_pearson.index, ax=axes[0, 0])
axes[0, 0].set_title("Pearson 상관계수")

sns.barplot(x=corr_spearman.values, y=corr_spearman.index, ax=axes[0, 1])
axes[0, 1].set_title("Spearman 상관계수")

sns.barplot(x=corr_kendall.values, y=corr_kendall.index, ax=axes[1, 0])
axes[1, 0].set_title("Kendall 상관계수")

# 히트맵
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, ax=axes[1, 1])
axes[1, 1].set_title("히트맵 (y와 X 변수 간 상관계수)")

plt.tight_layout()
plt.show()

# ✅ 상관계수 테이블 CSV 저장
output_path = r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\각종결과값\예측값vs변수_250409.csv'
corr_matrix.to_csv(output_path, encoding='utf-8-sig')
print(f"\n📁 상관계수 결과가 CSV로 저장되었습니다:\n{output_path}")