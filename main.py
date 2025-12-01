import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================================================
# matplotlib 한글 설정
# =========================================================
plt.rcParams['font.family'] = 'AppleGothic'   # 맥 한글 폰트
plt.rcParams['axes.unicode_minus'] = False


# =========================================================
# 1) 일별 기온 데이터 불러오기 (청주 2015~2024)
# =========================================================
temp_daily_path = "./data/청주지역_일별_기온데이터_2015_2024.csv"

# 인코딩 cp949 (기상청 CSV)
temp_daily = pd.read_csv(temp_daily_path, encoding="cp949")

# 컬럼 이름 공백 제거
temp_daily.columns = temp_daily.columns.str.strip()

# 일시/기온 컬럼 자동 탐색
date_col_candidates = [c for c in temp_daily.columns if "일시" in c]
if not date_col_candidates:
    raise ValueError("CSV 안에서 '일시'가 포함된 컬럼을 찾지 못함")
date_col = date_col_candidates[0]

temp_col_candidates = [c for c in temp_daily.columns if "평균기온" in c]
if not temp_col_candidates:
    raise ValueError("CSV 안에서 '평균기온'이 포함된 컬럼을 찾지 못함")
temp_col_raw = temp_col_candidates[0]

# 분석에 쓸 이름으로 통일
temp_daily = temp_daily.rename(columns={date_col: "일시", temp_col_raw: "평균기온"})

# '일시' → 날짜 형식으로 변환
# 1차: 2015.1.1 형식
dt1 = pd.to_datetime(temp_daily["일시"].astype(str),
                     format="%Y.%m.%d",
                     errors="coerce")
# 2차: pandas 자동 파싱 (혹시 다른 형식 섞여있을 때)
dt2 = pd.to_datetime(temp_daily["일시"].astype(str), errors="coerce")

temp_daily["일자"] = dt1.fillna(dt2)
temp_daily = temp_daily[temp_daily["일자"].notna()].copy()

# 연월(월의 첫날) 컬럼 생성 → 월별 집계용
temp_daily["연월"] = temp_daily["일자"].dt.to_period("M").dt.to_timestamp()

# ----------------- CDD / HDD (일 단위) -------------------
# 기준온도: 냉방 24℃, 난방 18℃
temp_daily["CDD"] = (temp_daily["평균기온"] - 24).clip(lower=0)
temp_daily["HDD"] = (18 - temp_daily["평균기온"]).clip(lower=0)

# ----------------- 월별로 집계 ---------------------------
#  - 평균기온: 월평균
#  - CDD/HDD: 월 누적 합계
temp = (
    temp_daily
    .groupby("연월", as_index=False)
    .agg({
        "평균기온": "mean",
        "CDD": "sum",
        "HDD": "sum",
    })
    .sort_values("연월")
    .reset_index(drop=True)
)

print("=== (월별) 기온 데이터 예시 ===")
print(temp.head())


# =========================================================
# 2) 월별 전력 데이터 불러오기 (청주시 주택용, 2015~2024)
# =========================================================
power_files = sorted(glob.glob("./data/청주지역_월별전기사용량/*.xlsx"))

power_list = []

for f in power_files:
    # 엑셀 잠금파일(~$...)은 건너뜀
    if os.path.basename(f).startswith("~$"):
        continue

    # 헤더가 4번째 줄 → 앞 3줄 skip
    df_p = pd.read_excel(f, skiprows=3, engine="openpyxl")

    # '년월'이 숫자인 행만 사용 (합계 행 제거)
    df_p = df_p[df_p["년월"].astype(str).str.isdigit()].copy()

    # 필요한 열만 사용
    df_p = df_p[["년월", "사용량(kWh)"]].copy()

    # 사용량 숫자로 변환 (콤마 제거)
    df_p["사용량(kWh)"] = (
        df_p["사용량(kWh)"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    # 200401 → datetime (해당 월의 1일)
    df_p["년월"] = pd.to_datetime(df_p["년월"].astype(str), format="%Y%m")

    df_p = df_p.rename(columns={"년월": "연월"})
    power_list.append(df_p)

# 여러 파일 합치기
power = pd.concat(power_list, ignore_index=True)

# 중복 연월 제거 후 정렬
power = power.sort_values("연월").drop_duplicates(subset="연월")

power = power.rename(columns={"사용량(kWh)": "전력사용량_kWh"})

print("\n=== 전력 데이터 예시 ===")
print(power.head())


# =========================================================
# 3) 월별 기온 + 월별 전력 데이터 합치기
# =========================================================
df = pd.merge(temp, power, on="연월", how="inner")
df = df.sort_values("연월").reset_index(drop=True)

df["연도"] = df["연월"].dt.year
df["월"] = df["연월"].dt.month

print("\n=== 합쳐진 데이터 (기온 + 전력) ===")
print(df.head())
print("총 행 개수:", len(df))


# =========================================================
# 4) groupby를 이용한 기초 통계 & 상관계수
# =========================================================

print("\n=== 연도별 전력사용량 통계 (mean, std, min, max) ===")
year_power_stat = df.groupby("연도")["전력사용량_kWh"].agg(["mean", "std", "min", "max"])
print(year_power_stat)

print("\n=== 연도별 평균기온 통계 (mean, std, min, max) ===")
year_temp_stat = df.groupby("연도")["평균기온"].agg(["mean", "std", "min", "max"])
print(year_temp_stat)

print("\n=== 전체 기초 통계량 ===")
print(df[["평균기온", "CDD", "HDD", "전력사용량_kWh"]].describe())

print("\n=== 상관계수 (평균기온 / CDD / HDD / 전력사용량) ===")
corr = df[["평균기온", "CDD", "HDD", "전력사용량_kWh"]].corr()
print(corr)

# 히트맵 (그래프 1)
plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("기온/CDD/HDD와 전력사용량 상관계수")
plt.tight_layout()
plt.show()


# =========================================================
# 5) 시계열 그래프 (월별 평균기온 vs 전력사용량)  ― 그래프 2
# =========================================================
fig, ax1 = plt.subplots(figsize=(12, 5))

ax1.plot(df["연월"], df["전력사용량_kWh"], label="전력사용량(kWh)", color="tab:orange")
ax1.set_xlabel("연월")
ax1.set_ylabel("전력사용량(kWh)", color="tab:orange")
ax1.tick_params(axis="y", labelcolor="tab:orange")

ax2 = ax1.twinx()
ax2.plot(df["연월"], df["평균기온"], label="평균기온(℃)", color="tab:blue")
ax2.set_ylabel("평균기온(℃)", color="tab:blue")
ax2.tick_params(axis="y", labelcolor="tab:blue")

plt.title("월별 평균기온과 전력사용량 추이 (청주시 주택용)")
fig.tight_layout()
plt.show()


# =========================================================
# 6) 산점도  ― 그래프 3,4,5
# =========================================================
plt.figure(figsize=(6, 5))
sns.scatterplot(x="평균기온", y="전력사용량_kWh", data=df)
plt.title("평균기온 vs 전력사용량 산점도")
plt.xlabel("평균기온(℃)")
plt.ylabel("전력사용량(kWh)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 5))
sns.scatterplot(x="CDD", y="전력사용량_kWh", data=df)
plt.title("CDD vs 전력사용량 산점도")
plt.xlabel("CDD (월 누적 냉방도일)")
plt.ylabel("전력사용량(kWh)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 5))
sns.scatterplot(x="HDD", y="전력사용량_kWh", data=df)
plt.title("HDD vs 전력사용량 산점도")
plt.xlabel("HDD (월 누적 난방도일)")
plt.ylabel("전력사용량(kWh)")
plt.tight_layout()
plt.show()


# =========================================================
# 7) 선형회귀 1: (평균기온, CDD, HDD) -> 전력사용량
# =========================================================
X = df[["평균기온", "CDD", "HDD"]]
y = df["전력사용량_kWh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n=== 회귀 1: (평균기온, CDD, HDD) → 전력사용량 ===")
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2  :", r2_score(y_test, y_pred))

coef = pd.Series(model.coef_, index=X.columns)
print("\n회귀 계수:")
print(coef)
print("절편:", model.intercept_)


# =========================================================
# 8) 선형회귀 2: (CDD, HDD만) -> 전력사용량
# =========================================================
X_cddhdd = df[["CDD", "HDD"]]
y = df["전력사용량_kWh"]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_cddhdd, y, test_size=0.2, random_state=42
)

model2 = LinearRegression()
model2.fit(X_train2, y_train2)

y_pred2 = model2.predict(X_test2)

print("\n=== 회귀 2: (CDD, HDD) → 전력사용량 ===")
print("MSE :", mean_squared_error(y_test2, y_pred2))
print("R2  :", r2_score(y_test2, y_pred2))

coef2 = pd.Series(model2.coef_, index=X_cddhdd.columns)
print("\n회귀 계수:")
print(coef2)
print("절편:", model2.intercept_)