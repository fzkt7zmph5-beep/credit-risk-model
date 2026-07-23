import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap
from datetime import datetime

# ============================================
@st.cache_resource
def load_all():
    model = joblib.load('lr_model.pkl')
    scaler = joblib.load('scaler.pkl')
    woe = joblib.load('woe_mappings.pkl')
    features = joblib.load('score_features.pkl')
    xgb = joblib.load('xgb_model.pkl')
    shap_exp = joblib.load('shap_explainer.pkl')
    return model, scaler, woe, features, xgb, shap_exp

model, scaler, woe_mappings, score_features, xgb_model, shap_explainer = load_all()

st.set_page_config(page_title='Credit Scoring System', page_icon='📊', layout='wide')

# ============================================
# 语言：用 session_state 保证持久化
# ============================================
if 'lang' not in st.session_state:
    st.session_state.lang = 'zh'  # 默认中文

# ============================================
# 所有文本定义（en / zh）
# ============================================
T = {
    'en': {
        'nav_overview': '🏠 Overview',
        'nav_assess': '🔮 Assessment',
        'nav_batch': '📦 Batch Scoring',
        'nav_report': '📈 Model Report',
        'title_overview': '📊 Credit Risk Assessment System',
        'subtitle_overview': 'An End-to-End FinTech Machine Learning Project',
        'goal_title': '🎯 Project Goal',
        'goal_text': 'Build a complete credit scorecard system simulating the risk assessment workflow used by banks and FinTech companies — from raw lending data through feature engineering, model training, stability testing, and cross-dataset validation, to a publicly accessible interactive web application.',
        'data_title': '📊 Data Overview',
        'data_items': [
            'Source: Lending Club (largest US P2P platform)',
            'Raw records: 2.26 million loans',
            'Modeling sample: 1.30 million completed loans',
            'Time span: 2007 – 2018',
            'Features: 18 engineered features',
            'Default rate: 20.07%',
        ],
        'tech_title': '⚙️ Tech Stack',
        'tech_code': 'Python · pandas · scikit-learn · XGBoost · LightGBM · SHAP\nNumPy · Matplotlib · Streamlit · Joblib\nWOE Encoding · IV Filtering · Scorecard Mapping\nPSI Test · Cutoff Analysis · Cross-Dataset Validation',
        'flow_title': '🔄 Pipeline',
        'flow_steps': [
            ('Data Processing', 'EDA + WOE + IV'),
            ('Modeling', 'LR vs XGBoost vs LightGBM'),
            ('Deployment', 'Streamlit Cloud'),
        ],
        'disclaimer': '⚠️ This system is for educational purposes only. Not actual credit advice.',
        'assess_title': '🔮 Real-time Credit Assessment',
        'assess_sub': 'Enter applicant information to get credit score, default probability, rating, and SHAP explanation.',
        'loan_info': 'Loan Information',
        'personal_info': 'Applicant Information',
        'loan_amnt': 'Loan Amount ($)',
        'term': 'Loan Term',
        'term_36': '36 months',
        'term_60': '60 months',
        'int_rate': 'Interest Rate (%)',
        'purpose': 'Loan Purpose',
        'sub_grade': 'Credit Sub-Grade',
        'annual_inc': 'Annual Income ($)',
        'dti': 'Debt-to-Income Ratio (%)',
        'home': 'Home Ownership',
        'emp': 'Employment Length',
        'verify': 'Income Verification',
        'btn_assess': '🔍 Assess My Credit',
        'result_title': '📋 Assessment Result',
        'credit_score': 'Credit Score',
        'default_prob': 'Default Probability',
        'rating_label': 'Credit Rating',
        'percentile': 'Score Percentile',
        'levels': ['Exceptional 🟢', 'Good 🔵', 'Fair 🟡', 'Caution 🟠', 'Risk 🔴'],
        'low_risk': '✅ Low Risk — Recommend approval',
        'med_risk': 'ℹ️ Moderate Risk — Manual review advised',
        'high_risk': '⚠️ Elevated Risk — Request additional documents or increase rate',
        'v_high_risk': '🔴 High Risk — Recommend decline or require collateral',
        'shap_title': '🔍 Why This Score?',
        'shap_cap': 'SHAP values show how each feature pushed the score (🔴 = riskier, 🔵 = safer).',
        'shap_xlabel': 'SHAP Value (🔵 = lowers risk, 🔴 = raises risk)',
        'shap_figtitle': 'Top 10 Features Influencing This Decision',
        'batch_title': '📦 Batch Credit Scoring',
        'batch_sub': 'Upload a CSV file with applicant data. The system will score all applicants and return a downloadable CSV.',
        'batch_template_btn': '📥 Download Template CSV',
        'upload_label': 'Upload applicant CSV',
        'batch_run_btn': 'Score All Applicants',
        'batch_download_btn': '📥 Download Scored Results',
        'batch_loaded': 'records loaded',
        'batch_success': 'records scored!',
        'report_title': '📈 Model Technical Report',
        'perf_title': '📊 Model Performance',
        'auc_label': 'AUC',
        'algo_label': 'Algorithm',
        'feat_label': 'Features',
        'sample_label': 'Training Samples',
        'compare_title': '⚡ Model Comparison',
        'lr_auc': 'Logistic Regression AUC',
        'xgb_auc': 'XGBoost AUC',
        'lgb_auc': 'LightGBM AUC',
        'compare_note': 'XGBoost outperforms LR by only ~1%. In credit scoring, Logistic Regression is preferred for its interpretability and regulatory compliance — every rejected application must be explainable.',
        'cross_title': '🧪 Cross-Dataset Validation',
        'cross_lc': 'Lending Club AUC',
        'cross_gmsc': 'Give Me Credit AUC',
        'cross_note': 'The same WOE + Logistic Regression methodology was applied to a completely independent dataset (Give Me Some Credit, 120K records, 10 features). AUC = 0.85 — confirming the approach generalizes beyond the Lending Club dataset.',
        'psi_title': '🔬 Model Stability: PSI = 0.0001',
        'psi_note': 'PSI measures prediction stability over time. Training data was split by time (early 60% vs. late 40%). PSI = 0.0001 is far below the 0.10 threshold — the model is highly stable and ready for production deployment.',
        'cutoff_title': '💼 Business Decision: Cutoff Analysis',
        'cutoff_note': 'The cutoff is the approval threshold. Lower cutoff = safer but fewer approvals. Higher cutoff = more approvals but higher bad rate. 20% is recommended — ~55% approval rate with ~11% bad rate.',
        'feat_title': '🏆 Feature Importance (XGBoost)',
        'feat_cap': 'sub_grade dominates at 65% — the platform\'s internal credit grade is the strongest predictor. Loan term ranks second at 9.5%.',
        'footer': '📄 Full analysis notebooks and code available on GitHub',
    },
    'zh': {
        'nav_overview': '🏠 项目概述',
        'nav_assess': '🔮 实时评估',
        'nav_batch': '📦 批量评估',
        'nav_report': '📈 模型报告',
        'title_overview': '📊 个人信用风险评估系统',
        'subtitle_overview': '端到端金融科技机器学习项目',
        'goal_title': '🎯 项目目标',
        'goal_text': '构建一套完整的信用评分卡系统，模拟银行和金融科技公司在信贷审批中的风控流程——从原始借贷数据出发，经过特征工程、模型训练、稳定性检测和跨数据集验证，最终部署为可公开访问的交互式在线评估工具。',
        'data_title': '📊 数据概览',
        'data_items': [
            '数据来源：Lending Club（美国最大 P2P 借贷平台）',
            '原始数据：226 万条贷款记录',
            '建模样本：130 万条已知结果的贷款',
            '时间跨度：2007 – 2018',
            '特征维度：18 个工程化特征',
            '违约率：20.07%',
        ],
        'tech_title': '⚙️ 技术栈',
        'tech_code': 'Python · pandas · scikit-learn · XGBoost · LightGBM · SHAP\nNumPy · Matplotlib · Streamlit · Joblib\nWOE 编码 · IV 筛选 · 评分卡映射\nPSI 检测 · Cutoff 分析 · 跨数据集验证',
        'flow_title': '🔄 项目流程',
        'flow_steps': [
            ('数据处理', 'EDA + WOE + IV'),
            ('建模对比', 'LR vs XGBoost vs LightGBM'),
            ('上线部署', 'Streamlit Cloud'),
        ],
        'disclaimer': '⚠️ 本系统基于历史数据统计规律，仅供学习研究使用，不构成实际信贷决策。',
        'assess_title': '🔮 实时信用评估',
        'assess_sub': '输入借款人信息，实时获取信用评分、违约概率、信用评级和 SHAP 解释。',
        'loan_info': '贷款信息',
        'personal_info': '个人信息',
        'loan_amnt': '贷款金额 ($)',
        'term': '贷款期限',
        'term_36': '36 个月',
        'term_60': '60 个月',
        'int_rate': '利率 (%)',
        'purpose': '贷款用途',
        'sub_grade': '信用子等级',
        'annual_inc': '年收入 ($)',
        'dti': '负债收入比 (%)',
        'home': '住房情况',
        'emp': '工作年限',
        'verify': '收入核验状态',
        'btn_assess': '🔍 评估我的信用',
        'result_title': '📋 评估结果',
        'credit_score': '信用评分',
        'default_prob': '违约概率',
        'rating_label': '信用评级',
        'percentile': '分数百分位',
        'levels': ['极好 🟢', '良好 🔵', '一般 🟡', '关注 🟠', '风险 🔴'],
        'low_risk': '✅ 低风险——建议优先审批',
        'med_risk': 'ℹ️ 中等风险——建议人工复核',
        'high_risk': '⚠️ 较高风险——建议补充材料或提高利率',
        'v_high_risk': '🔴 高风险——建议拒贷或要求担保',
        'shap_title': '🔍 为什么是这个分数？',
        'shap_cap': 'SHAP 值展示每个特征如何影响评分（🔴 = 推高风险，🔵 = 拉低风险）。',
        'shap_xlabel': 'SHAP 值（🔵 = 拉低风险，🔴 = 推高风险）',
        'shap_figtitle': '影响本次决策的 Top 10 特征',
        'batch_title': '📦 批量信用评分',
        'batch_sub': '上传包含申请人信息的 CSV 文件，系统将批量评分并返回可下载的结果文件。',
        'batch_template_btn': '📥 下载模板 CSV',
        'upload_label': '上传申请人 CSV 文件',
        'batch_run_btn': '批量评分',
        'batch_download_btn': '📥 下载评分结果',
        'batch_loaded': '条记录已加载',
        'batch_success': '条记录评分完成！',
        'report_title': '📈 模型技术报告',
        'perf_title': '📊 模型性能指标',
        'auc_label': 'AUC',
        'algo_label': '算法',
        'feat_label': '特征数',
        'sample_label': '训练样本',
        'compare_title': '⚡ 三模型对比',
        'lr_auc': '逻辑回归 AUC',
        'xgb_auc': 'XGBoost AUC',
        'lgb_auc': 'LightGBM AUC',
        'compare_note': 'XGBoost 仅比逻辑回归提升约 1%。在金融信贷场景中，逻辑回归因其可解释性、稳定性和监管合规性，通常优于复杂黑箱模型。每一笔拒贷都必须能被解释——逻辑回归的系数天然具有这种能力。',
        'cross_title': '🧪 跨数据集验证',
        'cross_lc': 'Lending Club AUC',
        'cross_gmsc': 'Give Me Credit AUC',
        'cross_note': '同一套 WOE + 逻辑回归方法应用于完全独立的数据集（Give Me Some Credit，12 万条，10 特征），AUC = 0.85。这证明该方法论不依赖于特定数据集，具备跨场景迁移能力。',
        'psi_title': '🔬 模型稳定性：PSI = 0.0001',
        'psi_note': 'PSI 检测模型在时间维度上的预测稳定性。将训练数据按时间切分为早期（前 60%）和近期（后 40%），PSI = 0.0001，远低于 0.1 的阈值，模型可直接部署上线。',
        'cutoff_title': '💼 业务决策：Cutoff 分析',
        'cutoff_note': 'Cutoff 是信贷审批的分数线。提高 cutoff = 更多人获批但坏账率上升，降低 cutoff = 更安全但通过率低。建议 20% 为均衡点，此时约 55% 通过率、约 11% 坏账率。',
        'feat_title': '🏆 特征重要性（XGBoost）',
        'feat_cap': 'sub_grade 独占 65% 重要性——平台内部评级是最强的预测信号。贷款期限以 9.5% 位居第二。',
        'footer': '📄 完整分析 Notebook 与代码见项目 GitHub 仓库',
    }
}

# ============================================
# 侧边栏
# ============================================
st.sidebar.title('📊 Credit Scoring')
st.sidebar.caption('v2.0 · 1.3M records · AUC 0.71')

# ---- 语言切换（用 key 强制刷新）----
def on_lang_change():
    val = st.session_state._lang_choice
    st.session_state.lang = 'zh' if val == '中文' else 'en'

lang_label = '中文' if st.session_state.lang == 'zh' else 'English'
idx = 1 if st.session_state.lang == 'zh' else 0

st.sidebar.radio(
    'Language / 语言',
    ['English', '中文'],
    index=idx,
    key='_lang_choice',
    on_change=on_lang_change
)

# 当前语言
t = T[st.session_state.lang]

# ---- 页面导航 ----
# 用 key 追踪当前页面，避免语言切换时跳回第一页
nav_options = [
    t['nav_overview'], t['nav_assess'], t['nav_batch'], t['nav_report']
]
page = st.sidebar.radio(
    '',
    nav_options,
    label_visibility='collapsed'
)

st.sidebar.divider()
st.sidebar.caption('Python · scikit-learn · XGBoost · SHAP')

# ============================================
# 页面 1：概述
# ============================================
if page == t['nav_overview']:
    st.title(t['title_overview'])
    st.caption(t['subtitle_overview'])
    st.divider()

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader(t['goal_title'])
        st.write(t['goal_text'])
        st.subheader(t['data_title'])
        for item in t['data_items']:
            st.markdown(f'- {item}')

    with c2:
        st.subheader(t['tech_title'])
        st.code(t['tech_code'], language=None)

    st.divider()
    st.subheader(t['flow_title'])
    cols = st.columns(len(t['flow_steps']))
    for i, (step, sub) in enumerate(t['flow_steps']):
        with cols[i]:
            st.metric(step, sub)

    st.divider()
    st.caption(t['disclaimer'])

# ============================================
# 页面 2：实时评估
# ============================================
elif page == t['nav_assess']:
    st.title(t['assess_title'])
    st.caption(t['assess_sub'])
    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(t['loan_info'])
        loan_amnt = st.number_input(t['loan_amnt'], min_value=500, max_value=40000, value=10000, step=500)
        term_num = st.selectbox(t['term'], [36, 60],
                                format_func=lambda x: t['term_36'] if x == 36 else t['term_60'])
        int_rate = st.slider(t['int_rate'], 5.0, 30.0, 12.0, 0.1)
        purpose = st.selectbox(t['purpose'], sorted(woe_mappings['purpose'].keys()))
        sub_grade = st.selectbox(t['sub_grade'], sorted(woe_mappings['sub_grade'].keys()))

    with c2:
        st.subheader(t['personal_info'])
        annual_inc = st.number_input(t['annual_inc'], min_value=5000, max_value=500000, value=60000, step=1000)
        dti = st.slider(t['dti'], 0.0, 50.0, 18.0, 0.1)
        home = st.selectbox(t['home'], sorted(woe_mappings['home_ownership'].keys()))
        emp = st.selectbox(t['emp'], sorted(woe_mappings['emp_length'].keys()))
        verify = st.selectbox(t['verify'], sorted(woe_mappings['verification_status'].keys()))

    st.divider()

    if st.button(t['btn_assess'], type='primary', use_container_width=True):
        with st.spinner('Computing...'):
            input_data = pd.DataFrame([{
                'sub_grade': sub_grade, 'home_ownership': home,
                'verification_status': verify, 'purpose': purpose,
                'dti': dti, 'inq_last_6mths': 0, 'open_acc': 10, 'pub_rec': 0,
                'revol_util': 50.0, 'delinq_2yrs': 0, 'credit_history_days': 3000,
                'term_num': term_num, 'loan_amnt': loan_amnt, 'int_rate': int_rate,
                'installment': loan_amnt / term_num * 1.3,
                'annual_inc': annual_inc, 'revol_bal': 15000, 'total_acc': 20,
                'emp_length': emp,
            }])

            for col in woe_mappings:
                if col in input_data.columns:
                    input_data[col] = input_data[col].map(woe_mappings[col]).fillna(0)

            input_vals = input_data[score_features].values
            X_input_scaled = scaler.transform(input_vals)
            prob = model.predict_proba(X_input_scaled)[0, 1]
            score = max(300, min(850, 850 - (prob * 550)))

        st.divider()
        st.subheader(t['result_title'])

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(t['credit_score'], f'{score:.0f} / 850')
        with c2:
            st.metric(t['default_prob'], f'{prob:.1%}')
        with c3:
            if score >= 750:
                level = t['levels'][0]
            elif score >= 680:
                level = t['levels'][1]
            elif score >= 600:
                level = t['levels'][2]
            elif score >= 500:
                level = t['levels'][3]
            else:
                level = t['levels'][4]
            st.metric(t['rating_label'], level)

        bar_val = (score - 300) / 550
        st.progress(bar_val, text=f'{t["percentile"]}: {bar_val:.0%}')

        st.divider()
        if prob < 0.10:
            st.success(t['low_risk'])
        elif prob < 0.20:
            st.info(t['med_risk'])
        elif prob < 0.35:
            st.warning(t['high_risk'])
        else:
            st.error(t['v_high_risk'])

        # SHAP 解释
        st.divider()
        st.subheader(t['shap_title'])
        st.caption(t['shap_cap'])

        try:
            shap_vals = shap_explainer.shap_values(input_vals)
            top_n = 10
            idx_sorted = np.argsort(np.abs(shap_vals[0]))[::-1][:top_n]

            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ['#C00000' if shap_vals[0][i] > 0 else '#2F5496' for i in idx_sorted]
            ax.barh(
                [score_features[i] for i in idx_sorted][::-1],
                [shap_vals[0][i] for i in idx_sorted][::-1],
                color=colors[::-1]
            )
            ax.axvline(x=0, color='black', linewidth=0.5)
            ax.set_xlabel(t['shap_xlabel'], fontsize=10)
            ax.set_title(t['shap_figtitle'], fontsize=12)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.info(f'SHAP error: {e}')

        st.caption(t['disclaimer'])

# ============================================
# 页面 3：批量评估
# ============================================
elif page == t['nav_batch']:
    st.title(t['batch_title'])
    st.caption(t['batch_sub'])
    st.divider()

    template = pd.DataFrame({
        'loan_amnt': [10000, 5000, 25000],
        'term_num': [36, 36, 60],
        'int_rate': [12.0, 7.5, 18.0],
        'purpose': ['debt_consolidation', 'credit_card', 'small_business'],
        'sub_grade': ['C1', 'A3', 'F4'],
        'annual_inc': [60000, 120000, 35000],
        'dti': [18.0, 8.0, 38.0],
        'home_ownership': ['MORTGAGE', 'MORTGAGE', 'RENT'],
        'emp_length': ['3 years', '10+ years', '< 1 year'],
        'verification_status': ['Source Verified', 'Not Verified', 'Verified'],
    })
    csv = template.to_csv(index=False).encode('utf-8')
    st.download_button(t['batch_template_btn'], data=csv, file_name='batch_template.csv', mime='text/csv')

    st.divider()
    uploaded = st.file_uploader(t['upload_label'], type='csv')

    if uploaded is not None:
        df_batch = pd.read_csv(uploaded)
        st.write(f'{len(df_batch)} {t["batch_loaded"]}:')
        st.dataframe(df_batch.head(5))

        if st.button(t['batch_run_btn'], type='primary'):
            with st.spinner('Scoring...'):
                for col in score_features:
                    if col not in df_batch.columns:
                        df_batch[col] = 0
                for col in woe_mappings:
                    if col in df_batch.columns:
                        df_batch[col] = df_batch[col].astype(str).map(woe_mappings[col]).fillna(0)

                batch_vals = df_batch[score_features].values
                batch_scaled = scaler.transform(batch_vals)
                probs = model.predict_proba(batch_scaled)[:, 1]
                scores = np.clip(850 - (probs * 550), 300, 850)

                df_batch['Credit_Score'] = scores.round(0).astype(int)
                df_batch['Default_Prob'] = (probs * 100).round(2).astype(str) + '%'
                df_batch['Rating'] = pd.cut(
                    scores, bins=[0, 500, 600, 680, 750, 1000],
                    labels=['Risk', 'Caution', 'Fair', 'Good', 'Exceptional']
                )

            st.success(f'{len(df_batch)} {t["batch_success"]}')
            st.dataframe(df_batch[['Credit_Score', 'Default_Prob', 'Rating']].head(10))

            result_csv = df_batch.to_csv(index=False).encode('utf-8')
            st.download_button(t['batch_download_btn'], data=result_csv,
                               file_name=f'scored_{datetime.now().strftime("%Y%m%d_%H%M")}.csv',
                               mime='text/csv')

# ============================================
# 页面 4：模型报告
# ============================================
else:
    st.title(t['report_title'])
    st.divider()

    st.subheader(t['perf_title'])
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(t['auc_label'], '0.7102')
    with m2:
        st.metric(t['algo_label'], 'Logistic Regression')
    with m3:
        st.metric(t['feat_label'], '18')
    with m4:
        st.metric(t['sample_label'], '1.04M')

    st.divider()

    st.subheader(t['compare_title'])
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(t['lr_auc'], '0.7102', delta='Benchmark')
    with c2:
        st.metric(t['xgb_auc'], '0.7194', delta='+1.3%', delta_color='off')
    with c3:
        st.metric(t['lgb_auc'], '0.7189', delta='+1.2%', delta_color='off')
    st.write(t['compare_note'])

    st.divider()

    st.subheader(t['cross_title'])
    cc1, cc2 = st.columns(2)
    with cc1:
        st.metric(t['cross_lc'], '0.7102', delta='18 features')
    with cc2:
        st.metric(t['cross_gmsc'], '0.8472', delta='10 features', delta_color='off')
    st.write(t['cross_note'])

    st.divider()

    st.subheader(t['psi_title'])
    st.write(t['psi_note'])
    try:
        st.image('psi_stability.png', use_container_width=True)
    except:
        pass

    st.divider()

    st.subheader(t['cutoff_title'])
    st.write(t['cutoff_note'])
    try:
        st.image('cutoff_analysis.png', use_container_width=True)
    except:
        pass

    st.divider()

    st.subheader(t['feat_title'])
    feat_data = pd.DataFrame({
        'Feature': ['sub_grade', 'term_num', 'home_ownership', 'dti', 'verification_status',
                     'int_rate', 'loan_amnt', 'annual_inc', 'installment', 'purpose',
                     'revol_util', 'open_acc', 'credit_history_days', 'total_acc',
                     'delinq_2yrs', 'revol_bal', 'inq_last_6mths', 'pub_rec'],
        'Importance': [0.6517, 0.0947, 0.0492, 0.0281, 0.0251,
                       0.0234, 0.0189, 0.0172, 0.0158, 0.0143,
                       0.0126, 0.0111, 0.0098, 0.0085,
                       0.0072, 0.0059, 0.0046, 0.0022]
    }).sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(feat_data['Feature'], feat_data['Importance'], color='steelblue')
    ax.set_xlabel('Importance')
    ax.set_title('XGBoost Feature Importance', fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)
    st.caption(t['feat_cap'])

    st.divider()
    st.caption(t['footer'])
