from personalized import p
import numpy as np
import time
from datetime import datetime, timedelta
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


LOGGER = logging.getLogger(__name__)
EMAIL_CONFIG = p.email
SMTP_HOST = EMAIL_CONFIG['host']
SMTP_PORT = EMAIL_CONFIG['port']

email_keys = [ 'isIncV',
    'isIncVJoint',
    'applicationType',
    'empLength',
    'addrState',
    'homeOwnership']

def _get_address(msg):
    return msg['To']

def _render_body(loans):
    body = '<html>'
    body += '<body><table border="1">'
    for loan in loans:
        body += '<tr>'
        for col in email_keys:
            body += '<td>' + str(loan[col]) + '</td>'
        body += '</tr>'
    body += '</table></body></html>'
    return body

def send_email(loans, subject, msg=None):
    if msg is None:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = EMAIL_CONFIG['username']
        msg['To'] = EMAIL_CONFIG['recipient']
        msg.attach(MIMEText(_render_body(loans), 'html'))
        with smtplib.SMTP(host=SMTP_HOST, port=SMTP_PORT) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(EMAIL_CONFIG['username'], EMAIL_CONFIG['password'])
            smtp.send_message(msg)
