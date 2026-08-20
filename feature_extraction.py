import re
import pandas as pd

# keywords commonly found in spam emails, some keywords used in nepali context such as name of payment wallets
URGENCY_KEYWORDS = ['urgent', 'verify', 'account', 'suspended', 'password', 'login', 'security', 'bank', 'action required', 'esewa', 'khalti', 'fonepay']

def extract_features(df_emails):
   
    features = pd.DataFrame()
    
    # length of the subject and body text
    features['text_length'] = df_emails['body'].apply(len)
    
    # counting urls embedded in the text
    features['url_count'] = df_emails['body'].apply(lambda x: len(re.findall(r'https?://[^\s]+', x)))
    

    features['urgency_score'] = df_emails['body'].apply(
        lambda x: sum(x.lower().count(kw) for kw in URGENCY_KEYWORDS)
    )
    
    features['has_ip_url'] = df_emails['body'].apply(
        lambda x: 1 if re.search(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', x) else 0
    )
    

    features['has_html_form'] = df_emails['body'].apply(
        lambda x: 1 if re.search(r'<form|<input', x, re.IGNORECASE) else 0
    )

    return features