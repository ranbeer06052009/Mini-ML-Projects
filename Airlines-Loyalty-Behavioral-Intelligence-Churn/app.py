import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="Airline Loyalty Intelligence", page_icon="✈️", layout="wide")

# Custom CSS for modern styling
st.markdown("""
<style>
    .reportview-container { background: #f0f2f6 }
    .big-font { font-size:30px !important; font-weight: bold; color: #1f77b4; }
    .metric-card { background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; }
    .metric-value { font-size: 36px; font-weight: bold; color: #e74c3c; }
    .metric-title { font-size: 16px; color: #7f8c8d; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

# Load Models and Data
@st.cache_resource
def load_assets():
    model = joblib.load('churn_model.pkl')
    kmeans = joblib.load('kmeans_model.pkl')
    scaler = joblib.load('seg_scaler.pkl')
    df = pd.read_csv('val_data.csv')
    try:
        flight_df = pd.read_csv('datasets/Customer Flight Activity.csv')
    except:
        flight_df = pd.DataFrame()
    return model, kmeans, scaler, df, flight_df

model, kmeans, scaler, df, flight_df = load_assets()

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Executive Dashboard", 
    "Customer Segments & CLV",
    "Seasonal Trends",
    "Retention Action Center", 
    "Campaign ROI Calculator", 
    "Scenario Simulator"
])

# Features definitions
categorical_features = ['Province', 'Gender', 'Education', 'Marital Status', 'Loyalty Card']
numeric_features = [
    'Salary', 'CLV', 'Hist_Total_Flights', 'Hist_Distance', 
    'Hist_Points_Accumulated', 'Hist_Points_Redeemed', 'Hist_Dollar_Cost', 
    'L6M_Total_Flights', 'L6M_Distance'
]
seg_features = [
    'Salary', 'Hist_Total_Flights', 'Hist_Distance', 
    'Hist_Points_Redeemed', 'Hist_Points_Accumulated'
]

def map_cluster_name(cluster_id):
    mapping = {
        0: "Moderate Flyers",
        1: "High Salary Occasional",
        2: "Low Engagement",
        3: "VIP Point Hoarders"
    }
    return mapping.get(cluster_id, "Unknown")

# Pre-calculate probabilities and clusters for global use
if 'Churn_Prob' not in df.columns:
    X_all = df[categorical_features + numeric_features]
    df['Churn_Prob'] = model.predict_proba(X_all)[:, 1]
    
    X_seg = df[seg_features].fillna(0)
    X_scaled = scaler.transform(X_seg)
    df['Cluster'] = kmeans.predict(X_scaled)
    df['Persona'] = df['Cluster'].apply(map_cluster_name)
    df['Risk_Category'] = pd.cut(df['Churn_Prob'], bins=[-0.1, 0.3, 0.6, 1.0], labels=['Low Risk', 'Medium Risk', 'High Risk'])

if page == "Executive Dashboard":
    st.markdown('<p class="big-font">Executive KPI Dashboard</p>', unsafe_allow_html=True)
    st.write("Overview of the Airline Loyalty Program health and future churn predictions.")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    total_members = len(df)
    high_risk_count = len(df[df['Churn_Prob'] > 0.6])
    avg_clv_at_risk = df[df['Churn_Prob'] > 0.6]['CLV'].sum()
    
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_members:,}</div><div class="metric-title">Total Active Members</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{high_risk_count:,}</div><div class="metric-title">High Risk Members (>60%)</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">${avg_clv_at_risk:,.0f}</div><div class="metric-title">CLV At Risk</div></div>', unsafe_allow_html=True)
    with col4:
        churn_rate = (high_risk_count / total_members) * 100
        st.markdown(f'<div class="metric-card"><div class="metric-value">{churn_rate:.1f}%</div><div class="metric-title">Predicted Churn Rate</div></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Churn Risk Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df['Churn_Prob'], bins=30, kde=True, color='red', ax=ax)
        ax.set_xlabel("Churn Probability")
        ax.axvline(0.6, color='black', linestyle='--')
        st.pyplot(fig)
        
    with c2:
        st.subheader("Risk by Loyalty Card Tier")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.countplot(data=df, x='Loyalty Card', hue='Risk_Category', palette='muted', ax=ax2)
        st.pyplot(fig2)
        
    st.markdown("---")
    st.subheader("Provincial Risk Breakdown")
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    sns.countplot(data=df, y='Province', hue='Risk_Category', palette='muted', ax=ax3)
    st.pyplot(fig3)

elif page == "Customer Segments & CLV":
    st.markdown('<p class="big-font">Behavioral Segments & CLV Critique</p>', unsafe_allow_html=True)
    st.write("Deconstructing the static CLV metric and exploring behavioral clusters.")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Population by Persona")
        fig, ax = plt.subplots(figsize=(8, 5))
        segment_counts = df['Persona'].value_counts()
        sns.barplot(y=segment_counts.index, x=segment_counts.values, palette='viridis', ax=ax)
        st.pyplot(fig)
        
    with c2:
        st.subheader("Behavioral Plot (Flights vs Points)")
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=df, x='Hist_Total_Flights', y='Hist_Points_Accumulated', hue='Persona', alpha=0.6, palette='bright', ax=ax2)
        st.pyplot(fig2)
        
    st.markdown("---")
    st.markdown("### The CLV Critique")
    st.error("**Finding**: CLV shows virtually zero correlation with historical flight activity or points. It is a lagging indicator.")
    
    c3, c4 = st.columns(2)
    with c3:
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        sns.regplot(data=df.sample(2000), x='CLV', y='Hist_Total_Flights', scatter_kws={'alpha':0.3}, line_kws={'color':'red'}, ax=ax3)
        ax3.set_title("CLV vs Historical Flights")
        st.pyplot(fig3)
    with c4:
        fig4, ax4 = plt.subplots(figsize=(8, 4))
        sns.regplot(data=df.sample(2000), x='CLV', y='Hist_Points_Redeemed', scatter_kws={'alpha':0.3}, line_kws={'color':'red'}, ax=ax4)
        ax4.set_title("CLV vs Points Redeemed")
        st.pyplot(fig4)

elif page == "Seasonal Trends":
    import plotly.express as px
    import plotly.graph_objects as go
    st.markdown('<p class="big-font">Interactive Flight Seasonality & Activity</p>', unsafe_allow_html=True)
    
    if not flight_df.empty:
        st.write("Use the sliders and filters to interactively explore seasonal travel patterns and point dynamics.")
        
        # Interactive Controls
        c1, c2 = st.columns(2)
        with c1:
            years = sorted(flight_df['Year'].unique())
            selected_years = st.multiselect("Filter by Year", options=years, default=years)
        with c2:
            min_flights = int(flight_df['Total Flights'].min())
            max_flights = int(flight_df['Total Flights'].max())
            flight_range = st.slider("Filter by Flight Count (per record)", min_value=min_flights, max_value=max_flights, value=(min_flights, max_flights))
            
        filtered_df = flight_df[(flight_df['Year'].isin(selected_years)) & 
                                (flight_df['Total Flights'] >= flight_range[0]) & 
                                (flight_df['Total Flights'] <= flight_range[1])]
        
        if not filtered_df.empty:
            # Monthly trend line chart using plotly
            monthly_flights = filtered_df.groupby('Month')['Total Flights'].sum().reset_index()
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            monthly_flights['Month_Name'] = monthly_flights['Month'].apply(lambda x: month_names[int(x)-1])
            
            fig1 = px.line(monthly_flights, x='Month_Name', y='Total Flights', markers=True, 
                           title="Total Flights Booked by Month",
                           labels={'Total Flights': 'Flights Booked', 'Month_Name': 'Month of Year'},
                           color_discrete_sequence=['#e74c3c'])
            fig1.update_xaxes(categoryorder='array', categoryarray=month_names)
            fig1.update_traces(line=dict(width=3), marker=dict(size=8))
            st.plotly_chart(fig1, use_container_width=True)
            
            st.markdown("---")
            
            # Another plot: Points Accumulated vs Redeemed over time
            st.subheader("Points Economy: Accumulation vs. Redemption")
            points_monthly = filtered_df.groupby('Month')[['Points Accumulated', 'Points Redeemed']].sum().reset_index()
            points_monthly['Month_Name'] = points_monthly['Month'].apply(lambda x: month_names[int(x)-1])
            
            fig2 = px.bar(points_monthly, x='Month_Name', y=['Points Accumulated', 'Points Redeemed'], 
                          barmode='group', title="Points Activity across the Year",
                          color_discrete_map={'Points Accumulated': '#3498db', 'Points Redeemed': '#f39c12'})
            fig2.update_xaxes(categoryorder='array', categoryarray=month_names)
            fig2.update_layout(yaxis_title="Volume of Points")
            st.plotly_chart(fig2, use_container_width=True)
            
            st.markdown("---")
            
            # Distance vs Flights scatter
            st.subheader("Flight Distance vs. Frequency")
            monthly_dist = filtered_df.groupby(['Year', 'Month'])[['Total Flights', 'Distance']].sum().reset_index()
            monthly_dist['Year'] = monthly_dist['Year'].astype(str)
            
            st.scatter_chart(monthly_dist, x='Distance', y='Total Flights', color='Year', use_container_width=True)
        else:
            st.warning("No data available for the selected filters.")
    else:
        st.warning("Flight Activity dataset not found for seasonal plotting.")

elif page == "Retention Action Center":
    st.markdown('<p class="big-font">Retention Action Center</p>', unsafe_allow_html=True)
    st.write("Identify who needs attention immediately and deploy our automated retention playbooks without any manual guesswork.")
    
    st.subheader("🔥 Priority At-Risk Queue")
    st.write("These are the top customers currently predicted to churn. Select one from the dropdown below to take action.")
    
    # Get top high-risk customers
    high_risk_queue = df[df['Churn_Prob'] > 0.6].sort_values(by='Churn_Prob', ascending=False).head(50)
    
    # Create a clean display dataframe
    display_queue = high_risk_queue[['Loyalty Number', 'Loyalty Card', 'Persona', 'Churn_Prob', 'CLV']].copy()
    display_queue['Churn_Prob'] = (display_queue['Churn_Prob'] * 100).round(1).astype(str) + '%'
    display_queue['CLV'] = display_queue['CLV'].apply(lambda x: f"${x:,.0f}")
    
    st.dataframe(display_queue, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Deploy Retention Playbook")
    
    # Dropdown to select a user from the queue instead of manual typing
    options = ["-- Select a Customer ID --"] + list(high_risk_queue['Loyalty Number'].astype(str).values)
    search_id_str = st.selectbox("Select a customer from the priority queue to generate their intervention playbook:", options=options)
    
    if search_id_str != "-- Select a Customer ID --":
        try:
            search_id = int(search_id_str)
            customer = df[df['Loyalty Number'] == search_id]
            if customer.empty:
                st.warning("Customer not found.")
            else:
                customer = customer.iloc[0]
                st.subheader(f"Customer Profile: #{search_id}")
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Loyalty Tier", customer['Loyalty Card'])
                c2.metric("CLV", f"${customer['CLV']:,.2f}")
                
                risk = customer['Churn_Prob']
                risk_color = "red" if risk > 0.6 else "orange" if risk > 0.4 else "green"
                c3.markdown(f"**Churn Risk:** <span style='color:{risk_color}; font-size:24px;'>{risk*100:.1f}%</span>", unsafe_allow_html=True)
                
                st.markdown(f"**Behavioral Persona:** {customer['Persona']}")
                
                # Retention Playbook Logic
                st.markdown("### Recommended Intervention Playbook")
                if risk > 0.6:
                    if customer['Persona'] == "VIP Point Hoarders":
                        st.info("**PLAYBOOK: VIP Reactivation**\n- **Who:** Account Manager / VIP Concierge\n- **When:** Immediately (Next 48 Hours)\n- **Why:** High value user showing sudden disengagement.\n- **Action:** Direct phone call offering a complimentary cabin upgrade on their next booked flight within 60 days, and a fast-track points redemption catalog.")
                    elif customer['Loyalty Card'] in ['Aurora', 'Nova']:
                        st.warning("**PLAYBOOK: Tier Defense Bonus**\n- **Who:** Automated Marketing System\n- **When:** Next Email Cycle\n- **Why:** At-risk user with premium tier status.\n- **Action:** Send a targeted email offering 5,000 bonus points if they book a flight within 14 days. Subject: 'We Miss You - Claim Your 5,000 Points'.")
                    else:
                        st.success("**PLAYBOOK: Standard Reactivation**\n- **Who:** Automated Marketing System\n- **When:** Next Email Cycle\n- **Why:** General member at risk.\n- **Action:** Offer double points on their next flight.")
                else:
                    st.write("Customer is healthy. No intervention required at this time.")
                    
        except ValueError:
            st.warning("Please enter a valid numeric Loyalty Number.")

elif page == "Campaign ROI Calculator":
    st.markdown('<p class="big-font">Campaign ROI Simulator</p>', unsafe_allow_html=True)
    
    at_risk_df = df[df['Churn_Prob'] > 0.6]
    target_count = len(at_risk_df)
    
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Total High-Risk Customers", f"{target_count:,}")
        cost_per_contact = st.slider("Cost per Intervention ($)", 1, 50, 15)
        conversion_rate = st.slider("Expected Retention Success Rate (%)", 1, 50, 10) / 100.0
        avg_retained_value = st.slider("Avg Value of Retained Customer ($)", 100, 2000, 800)
        
        total_cost = target_count * cost_per_contact
        customers_saved = target_count * conversion_rate
        total_value_saved = customers_saved * avg_retained_value
        roi = ((total_value_saved - total_cost) / total_cost) * 100 if total_cost > 0 else 0
        
        st.markdown("### Results")
        st.metric("Campaign Cost", f"${total_cost:,.0f}")
        st.metric("Revenue Saved", f"${total_value_saved:,.0f}")
        roi_color = "green" if roi > 0 else "red"
        st.markdown(f"**Net ROI:** <span style='color:{roi_color}; font-size:32px;'>{roi:.1f}%</span>", unsafe_allow_html=True)
        
    with c2:
        st.subheader("ROI Matrix Visualization")
        costs = np.arange(5, 55, 10)
        conversions = np.linspace(0.05, 0.25, 5)
        roi_matrix = np.zeros((len(costs), len(conversions)))
        
        for i, c in enumerate(costs):
            for j, conv in enumerate(conversions):
                tc = target_count * c
                sr = target_count * conv * avg_retained_value
                roi_matrix[i, j] = ((sr - tc) / tc) * 100
                
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(roi_matrix, annot=True, fmt='.0f', cmap='RdYlGn', 
                    xticklabels=[f'{int(x*100)}%' for x in conversions], 
                    yticklabels=[f'${x}' for x in costs], ax=ax)
        ax.set_title('Net ROI (%) at various Cost & Conversion scenarios')
        ax.set_xlabel('Campaign Conversion Rate')
        ax.set_ylabel('Cost per Intervention ($)')
        st.pyplot(fig)

elif page == "Scenario Simulator":
    st.markdown('<p class="big-font">Interactive Scenario Simulator</p>', unsafe_allow_html=True)
    st.write("Test how behavioral changes affect the churn probability of a hypothetical customer.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Profile")
        prov = st.selectbox("Province", df['Province'].unique())
        gen = st.selectbox("Gender", df['Gender'].unique())
        edu = st.selectbox("Education", df['Education'].unique())
        mar = st.selectbox("Marital Status", df['Marital Status'].unique())
        card = st.selectbox("Loyalty Card", df['Loyalty Card'].unique())
        
        sal = st.number_input("Salary", min_value=0, value=75000, step=5000)
        clv = st.number_input("CLV", min_value=0, value=5000, step=500)
        
    with col2:
        st.subheader("Behavioral Indicators")
        hist_fl = st.slider("All-Time Flights", 0, 100, 20)
        hist_dist = st.slider("All-Time Distance", 0, 150000, 30000)
        hist_acc = st.slider("Points Accumulated", 0, 100000, 45000)
        hist_red = st.slider("Points Redeemed", 0, 100000, 10000)
        hist_dol = st.slider("Dollar Value Redeemed", 0, 1000, 200)
        
        l6m_fl = st.slider("Last 6 Months Flights", 0, 30, 2)
        l6m_dist = st.slider("Last 6 Months Distance", 0, 50000, 2500)
        
    # Build dataframe
    input_data = pd.DataFrame({
        'Province': [prov], 'Gender': [gen], 'Education': [edu], 'Marital Status': [mar], 'Loyalty Card': [card],
        'Salary': [sal], 'CLV': [clv],
        'Hist_Total_Flights': [hist_fl], 'Hist_Distance': [hist_dist], 
        'Hist_Points_Accumulated': [hist_acc], 'Hist_Points_Redeemed': [hist_red], 'Hist_Dollar_Cost': [hist_dol],
        'L6M_Total_Flights': [l6m_fl], 'L6M_Distance': [l6m_dist]
    })
    
    pred_prob = model.predict_proba(input_data)[0][1]
    
    st.markdown("---")
    st.markdown("### Prediction Result")
    color = "red" if pred_prob > 0.5 else "green"
    st.markdown(f"Predicted Probability of Churning: **<span style='color:{color}; font-size:24px;'>{pred_prob*100:.1f}%</span>**", unsafe_allow_html=True)
