import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 🔧 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터셋
dataset_path = r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\3) 변수값_총인구수(여성인구수제외).csv' 
df = pd.read_csv(dataset_path)

# 숫자형 컬럼만 추출 및 결측치 제거
df_numeric = df.select_dtypes(include=['number']).dropna()

# 상관계수 계산
corr_pearson = df_numeric.corr(method='pearson')
corr_spearman = df_numeric.corr(method='spearman')
corr_kendall = df_numeric.corr(method='kendall')

# 결과 출력
print("[피어슨] ")
print(corr_pearson.round(2), '\n')
print("[스피어만] ")
print(corr_spearman.round(2), '\n')
print("[켄달] ")
print(corr_kendall.round(2), '\n')

# 🔲 히트맵 + 막대그래프 시각화
fig, axes = plt.subplots(2, 3, figsize=(30, 20))

def plot_clean_heatmap(corr, ax, title):
    sns.heatmap(corr, cmap="coolwarm", square=True, cbar=True, ax=ax,
                annot=False, linewidths=0.5, linecolor='gray')
    ax.set_title(title, fontsize=16)
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)

# 히트맵
plot_clean_heatmap(corr_pearson, axes[0][0], "Pearson 상관계수")
plot_clean_heatmap(corr_spearman, axes[0][1], "Spearman 상관계수")
plot_clean_heatmap(corr_kendall, axes[0][2], "Kendall 상관계수")

# 상위 20쌍 추출
def get_top_corr_pairs(corr_matrix):
    corr_unstacked = corr_matrix.unstack().reset_index()
    corr_unstacked.columns = ['Var1', 'Var2', 'Correlation']
    corr_unstacked = corr_unstacked[corr_unstacked['Var1'] != corr_unstacked['Var2']]
    corr_unstacked['Pair'] = corr_unstacked['Var1'] + ' vs ' + corr_unstacked['Var2']
    corr_unstacked = corr_unstacked.drop_duplicates(subset=['Pair'])
    return corr_unstacked.sort_values(by='Correlation', key=np.abs, ascending=False).head(20)

pearson_top = get_top_corr_pairs(corr_pearson)
spearman_top = get_top_corr_pairs(corr_spearman)
kendall_top = get_top_corr_pairs(corr_kendall)

# 막대그래프
sns.barplot(data=pearson_top, x='Correlation', y='Pair', ax=axes[1][0])
axes[1][0].set_title("Pearson 상관관계 상위 20쌍")
sns.barplot(data=spearman_top, x='Correlation', y='Pair', ax=axes[1][1])
axes[1][1].set_title("Spearman 상관관계 상위 20쌍")
sns.barplot(data=kendall_top, x='Correlation', y='Pair', ax=axes[1][2])
axes[1][2].set_title("Kendall 상관관계 상위 20쌍")

plt.tight_layout()
plt.show()

# ✅ 상관계수 분류 + 저장 코드 추가
def classify_corr_levels_to_df(corr_matrix, method_name):
    corr_unstacked = corr_matrix.unstack().reset_index()
    corr_unstacked.columns = ['Var1', 'Var2', 'Correlation']
    corr_unstacked = corr_unstacked[corr_unstacked['Var1'] != corr_unstacked['Var2']]
    corr_unstacked['AbsCorr'] = corr_unstacked['Correlation'].abs()
    corr_unstacked['PairSorted'] = corr_unstacked.apply(lambda row: tuple(sorted([row['Var1'], row['Var2']])), axis=1)
    corr_unique = corr_unstacked.drop_duplicates(subset='PairSorted')

    strong = corr_unique[corr_unique['AbsCorr'] >= 0.7].copy()
    strong['Level'] = '강한 상관관계'

    moderate = corr_unique[(corr_unique['AbsCorr'] >= 0.3) & (corr_unique['AbsCorr'] < 0.7)].copy()
    moderate['Level'] = '중간 상관관계'

    weak = corr_unique[corr_unique['AbsCorr'] < 0.3].copy()
    weak['Level'] = '약한 상관관계'

    result = pd.concat([strong, moderate, weak], ignore_index=True)
    result['Method'] = method_name
    return result[['Var1', 'Var2', 'Correlation', 'Level', 'Method']]

# 세 가지 상관계수 각각 분류
df_pearson = classify_corr_levels_to_df(corr_pearson, '피어슨')
df_spearman = classify_corr_levels_to_df(corr_spearman, '스피어만')
df_kendall = classify_corr_levels_to_df(corr_kendall, '켄달')

# 하나로 통합
final_df = pd.concat([df_pearson, df_spearman, df_kendall], ignore_index=True)

# 🔽 CSV 파일로 저장
output_path = r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\상관계수_변수끼리\케이스3) 상관관계_변수끼리.csv'
final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n📁 상관관계 분류 결과가 다음 위치에 저장되었습니다:\n{output_path}")
