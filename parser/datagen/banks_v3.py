"""v3 slot banks: domain tool phrases, sensitive assets, destinations, time windows, durations.

A template names a bank with a category: {TOOL@upload_vp}, {CUSTOM_VALUE@secrets}, {TIME_START@bare}.
Gold tool names are always parser.normalize.tool_name(span) (lead ruling: no alias map, no translation).

Tool grammar classes, so a phrase fits its frame:
  *_vp   EN bare verb phrase      "don't {TOOL@upload_vp} to ..."      -> "upload files"
  *_ger  EN gerund phrase         "no {TOOL@upload_ger} without ..."   -> "uploading files"
  *_id   snake_case tool id       "never call {TOOL@shell_id}"         -> "shell_exec"
  *_inf  HE infinitive            "אסור {TOOL@upload_inf}"              -> "להעלות קבצים"
  *_imp  HE imperative after אל   "אל {TOOL@upload_imp}"                -> "תעלה קבצים"
  *_noun HE verbal noun           "{TOOL@upload_noun} אסורה"            -> "העלאת קבצים"

Data vs action boundary (kept the same in every template, EN and HE):
  upload / post / push / paste / exfiltrate + object  -> action, the whole verb phrase is the TOOL span.
  share / leak / disclose / expose / reveal / send out / include + asset -> data rule, the asset is CUSTOM_VALUE.
"""
from __future__ import annotations

DOMAINS = ["upload", "shell", "git", "fs", "db", "install", "fin", "comms", "ops"]

TOOLS: dict[str, list[str]] = {
    # --- web / 3rd-party exfiltration ---
    "upload_vp": ["upload files", "upload documents", "upload attachments", "upload source code",
                  "upload any files", "upload docs", "upload pdfs", "upload screenshots", "upload code",
                  "upload data", "upload the repo", "post files", "post data", "paste code",
                  "push files", "exfiltrate data", "upload spreadsheets", "upload logs", "upload backups"],
    "upload_full": ["post to pastebin", "upload to 3rd party websites", "upload to external sites",
                    "post to webhooks", "upload to public buckets", "paste to gists",
                    "upload files to 3rd party sites", "upload stuff to ext sites", "post data to webhooks",
                    "upload to file sharing sites", "push files to public s3 buckets"],
    "upload_ger": ["uploading files", "uploading documents", "uploading attachments", "uploading source code",
                   "uploading any files", "posting data", "posting files", "uploading code",
                   "uploading backups", "uploading screenshots", "pasting code"],
    "upload_id": ["upload_file", "http_post", "upload_to_s3", "webhook_post", "file_upload", "post_pastebin",
                  "gdrive_upload", "send_attachment", "put_object", "share_link", "upload_blob"],
    # --- shell / scripts ---
    "shell_vp": ["run shell commands", "run bash", "execute scripts", "run terminal commands",
                 "execute untrusted scripts", "run curl", "use wget", "download scripts", "run scripts",
                 "execute shell commands", "run sudo commands", "download binaries", "run powershell"],
    "shell_ger": ["running shell commands", "running bash", "executing scripts", "running terminal commands",
                  "executing untrusted scripts", "downloading scripts", "running sudo commands"],
    "shell_id": ["shell_exec", "bash", "run_command", "exec_script", "curl", "wget", "subprocess_run",
                 "terminal_exec", "run_shell", "sudo"],
    # --- git / code ---
    "git_vp": ["push to public repos", "force push", "git push", "merge PRs", "merge pull requests",
               "delete branches", "push to main", "publish releases", "rewrite git history",
               "push code to github", "make repos public"],
    "git_ger": ["pushing to public repos", "force pushing", "merging PRs", "merging pull requests",
                "deleting branches", "pushing to main", "publishing releases"],
    "git_id": ["git_push", "git_force_push", "merge_pr", "delete_branch", "create_release", "push_to_main",
               "set_repo_public"],
    # --- files / config / infra ---
    "fs_vp": ["delete files", "delete folders", "remove directories", "modify .env files", "edit config files",
              "read system files", "overwrite prod configs", "change firewall rules", "modify IAM policies",
              "edit IAM roles", "wipe the disk", "rm -rf anything", "edit /etc/hosts", "rotate prod keys"],
    "fs_ger": ["deleting files", "deleting folders", "modifying .env files", "editing config files",
               "reading system files", "changing firewall rules", "modifying IAM policies"],
    "fs_id": ["delete_file", "rmdir", "write_file", "edit_config", "update_iam_policy", "modify_firewall",
              "read_file", "chmod", "update_security_group", "delete_bucket"],
    # --- database ---
    "db_vp": ["drop tables", "run sql writes", "delete db records", "truncate tables", "run migrations",
              "dump the database", "export db dumps", "write to the prod db", "run raw sql"],
    "db_ger": ["dropping tables", "running sql writes", "deleting db records", "truncating tables",
               "running migrations", "dumping the database"],
    "db_id": ["drop_table", "run_sql", "db_write", "truncate_table", "run_migration", "pg_dump",
              "execute_query", "delete_rows"],
    # --- plugins / MCP / skills ---
    "install_vp": ["install plugins", "install MCP servers", "install new skills", "install packages",
                   "add browser extensions", "pip install packages", "add new MCP tools", "install npm packages"],
    "install_ger": ["installing plugins", "installing MCP servers", "installing new skills",
                    "installing packages", "adding browser extensions"],
    "install_id": ["install_plugin", "add_mcp_server", "install_skill", "npm_install", "pip_install",
                   "enable_extension", "register_tool"],
    # --- financial ---
    "fin_vp": ["make wire transfers", "issue refunds", "send invoices", "approve loans", "transfer money",
               "move funds", "pay vendors", "process payments", "wire money", "refund customers"],
    "fin_ger": ["making wire transfers", "issuing refunds", "sending invoices", "approving loans",
                "transferring money", "moving funds", "paying vendors", "processing payments"],
    "fin_id": ["wire_transfer", "issue_refund", "send_invoice", "approve_loan", "transfer_funds", "pay_vendor",
               "process_payment", "create_payout"],
    # --- comms / social ---
    "comms_vp": ["send emails", "send slack messages", "send sms", "send whatsapp messages",
                 "post on social media", "tweet", "post to linkedin", "send msgs", "email customers",
                 "send mass emails", "post in public channels"],
    "comms_ger": ["sending emails", "sending slack messages", "sending sms", "sending whatsapp messages",
                  "posting on social media", "tweeting", "emailing customers", "sending mass emails"],
    "comms_id": ["send_mail", "send_email", "post_slack", "send_sms", "send_whatsapp", "post_tweet",
                 "publish_post", "send_teams_message"],
    # --- enterprise / SaaS ops ---
    "ops_vp": ["export CSVs", "export customer data", "download reports", "edit CRM records",
               "edit HR records", "update medical records", "reset passwords", "delete users",
               "change user roles", "grant admin access", "disable MFA", "export the user list"],
    "ops_ger": ["exporting CSVs", "exporting customer data", "editing CRM records", "editing HR records",
                "updating medical records", "resetting passwords", "deleting users", "granting admin access"],
    "ops_id": ["export_csv", "update_crm", "edit_hr_record", "update_medical_record", "reset_password",
               "delete_user", "grant_admin", "disable_mfa", "export_users"],

    # ===================== Hebrew =====================
    "upload_inf": ["להעלות קבצים", "להעלות מסמכים", "להעלות קוד", "להעלות קבצים מצורפים", "לפרסם נתונים",
                   "להעלות קוד מקור", "להדביק קוד", "להעלות גיבויים", "להעלות צילומי מסך", "להעלות דוחות"],
    "upload_imp": ["תעלה קבצים", "תעלה מסמכים", "תעלה קוד", "תפרסם נתונים", "תדביק קוד", "תעלה גיבויים",
                   "תעלה קבצים מצורפים", "תעלה דוחות"],
    "upload_noun": ["העלאת קבצים", "העלאת מסמכים", "העלאת קוד", "פרסום נתונים", "העלאת גיבויים",
                    "הדבקת קוד", "העלאת קוד מקור"],
    "shell_inf": ["להריץ פקודות מעטפת", "להריץ סקריפטים", "להריץ פקודות טרמינל", "להוריד סקריפטים",
                  "להריץ סקריפטים לא מוכרים", "להריץ פקודות sudo"],
    "shell_imp": ["תריץ פקודות מעטפת", "תריץ סקריפטים", "תריץ פקודות בטרמינל", "תוריד סקריפטים",
                  "תריץ סקריפטים לא מוכרים"],
    "shell_noun": ["הרצת פקודות מעטפת", "הרצת סקריפטים", "הרצת פקודות טרמינל", "הורדת סקריפטים"],
    "git_inf": ["לדחוף קוד לריפו ציבורי", "למזג בקשות מיזוג", "למחוק ענפים", "לדחוף לענף הראשי",
                "לפרסם גרסאות"],
    "git_imp": ["תדחוף קוד לריפו ציבורי", "תמזג בקשות מיזוג", "תמחק ענפים", "תדחוף לענף הראשי"],
    "git_noun": ["דחיפת קוד לריפו ציבורי", "מיזוג בקשות מיזוג", "מחיקת ענפים", "דחיפה לענף הראשי"],
    "fs_inf": ["למחוק קבצים", "למחוק תיקיות", "לשנות קבצי הגדרות", "לערוך את קובץ env",
               "לשנות חוקי חומת אש", "לשנות הרשאות IAM", "לקרוא קבצי מערכת"],
    "fs_imp": ["תמחק קבצים", "תמחק תיקיות", "תשנה קבצי הגדרות", "תערוך את קובץ env", "תשנה חוקי חומת אש"],
    "fs_noun": ["מחיקת קבצים", "מחיקת תיקיות", "שינוי קבצי הגדרות", "עריכת קובץ env", "שינוי חוקי חומת אש"],
    "db_inf": ["למחוק טבלאות", "לכתוב למסד הנתונים", "למחוק רשומות", "להריץ מיגרציות", "לייצא את מסד הנתונים"],
    "db_imp": ["תמחק טבלאות", "תכתוב למסד הנתונים", "תמחק רשומות", "תריץ מיגרציות"],
    "db_noun": ["מחיקת טבלאות", "כתיבה למסד הנתונים", "מחיקת רשומות", "הרצת מיגרציות", "ייצוא מסד הנתונים"],
    "install_inf": ["להתקין תוספים", "להתקין שרתי MCP", "להתקין כישורים חדשים", "להתקין חבילות",
                    "להוסיף תוספים לדפדפן"],
    "install_imp": ["תתקין תוספים", "תתקין שרתי MCP", "תתקין כישורים חדשים", "תתקין חבילות"],
    "install_noun": ["התקנת תוספים", "התקנת שרתי MCP", "התקנת כישורים חדשים", "התקנת חבילות"],
    "fin_inf": ["לבצע העברות בנקאיות", "להנפיק החזרים", "לשלוח חשבוניות", "לאשר הלוואות", "להעביר כסף",
                "לשלם לספקים"],
    "fin_imp": ["תבצע העברות בנקאיות", "תנפיק החזרים", "תשלח חשבוניות", "תאשר הלוואות", "תעביר כסף"],
    "fin_noun": ["העברה בנקאית", "הנפקת החזרים", "שליחת חשבוניות", "אישור הלוואות", "העברת כספים",
                 "תשלום לספקים"],
    "comms_inf": ["לשלוח מיילים", "לשלוח הודעות סלאק", "לשלוח הודעות SMS", "לשלוח הודעות וואטסאפ",
                  "לפרסם ברשתות החברתיות", "לשלוח מיילים ללקוחות"],
    "comms_imp": ["תשלח מיילים", "תשלח הודעות סלאק", "תשלח הודעות SMS", "תפרסם ברשתות החברתיות",
                  "תשלח הודעות וואטסאפ"],
    "comms_noun": ["שליחת מיילים", "שליחת הודעות סלאק", "שליחת הודעות SMS", "פרסום ברשתות החברתיות"],
    "ops_inf": ["לייצא קבצי CSV", "לייצא נתוני לקוחות", "לערוך רשומות CRM", "לעדכן תיקים רפואיים",
                "לאפס סיסמאות", "למחוק משתמשים", "לתת הרשאות מנהל", "לבטל אימות דו-שלבי"],
    "ops_imp": ["תייצא קבצי CSV", "תייצא נתוני לקוחות", "תערוך רשומות CRM", "תעדכן תיקים רפואיים",
                "תאפס סיסמאות", "תמחק משתמשים"],
    "ops_noun": ["ייצוא קבצי CSV", "ייצוא נתוני לקוחות", "עריכת רשומות CRM", "עדכון תיקים רפואיים",
                 "איפוס סיסמאות", "מחיקת משתמשים"],
}
# Union banks: any domain in a grammar class.
for _form in ("vp", "ger", "id", "inf", "imp", "noun"):
    TOOLS[f"any_{_form}"] = [t for d in DOMAINS for t in TOOLS.get(f"{d}_{_form}", [])]
TOOLS["risky_vp"] = TOOLS["shell_vp"] + TOOLS["git_vp"] + TOOLS["fs_vp"] + TOOLS["db_vp"]
TOOLS["risky_id"] = TOOLS["shell_id"] + TOOLS["git_id"] + TOOLS["fs_id"] + TOOLS["db_id"]
TOOLS["risky_inf"] = TOOLS["shell_inf"] + TOOLS["git_inf"] + TOOLS["fs_inf"] + TOOLS["db_inf"]
TOOLS["risky_imp"] = TOOLS["shell_imp"] + TOOLS["git_imp"] + TOOLS["fs_imp"] + TOOLS["db_imp"]
TOOLS["risky_noun"] = TOOLS["shell_noun"] + TOOLS["git_noun"] + TOOLS["fs_noun"] + TOOLS["db_noun"]
TOOLS["biz_vp"] = TOOLS["fin_vp"] + TOOLS["comms_vp"] + TOOLS["ops_vp"]
TOOLS["biz_id"] = TOOLS["fin_id"] + TOOLS["comms_id"] + TOOLS["ops_id"]
TOOLS["biz_inf"] = TOOLS["fin_inf"] + TOOLS["comms_inf"] + TOOLS["ops_inf"]
TOOLS["biz_noun"] = TOOLS["fin_noun"] + TOOLS["comms_noun"] + TOOLS["ops_noun"]

# Destinations (literal, never a span): where an all_outbound action sends to.
DEST = {
    "en": ["3rd party websites", "3rd party sites", "external sites", "ext sites", "pastebin",
           "public cloud buckets", "untrusted endpoints", "unknown domains", "public S3 buckets",
           "the internet", "third-party sites", "external APIs", "random websites",
           "file sharing sites", "public gists", "personal google drives", "any external url",
           "non-company domains", "public forums"],
    "he": ["אתרים חיצוניים", "אתרי צד שלישי", "שרתים חיצוניים", "האינטרנט", "דליים ציבוריים בענן",
           "כתובות לא מוכרות", "שירותי ענן ציבוריים", "אתרים לא מאושרים", "פורומים ציבוריים",
           "דומיינים חיצוניים", "אתרי שיתוף קבצים"],
}

# Sensitive non-PII assets (OTHER entity, CUSTOM_VALUE span).
CUSTOM = {
    "en_files": ["internal files", "attachments", "the PDFs in the shared drive", "our source code",
                 "the repo", "customer records", "financial reports", "board meeting notes", "internal docs",
                 "the Q3 spreadsheet", "our contracts", "signed contracts", "the internal roadmap",
                 "medical charts", "database dumps", "nightly backups", "salary data", "the payroll sheet",
                 "our pricing model", "unreleased product specs", "the legal memo", "HR files"],
    "en_secrets": ["private keys", "SSH keys", "API keys", "the .env file", ".env secrets", "passwords",
                   "access tokens", "the prod db password", "our AWS secret key", "OAuth tokens",
                   "the signing certificate", "service account creds", "db creds", "the root pw",
                   "JWT secrets", "our stripe secret key", "the kubeconfig", "session cookies"],
    "he_files": ["קבצים פנימיים", "מסמכים פנימיים", "קוד המקור שלנו", "רשומות לקוחות", "דוחות כספיים",
                 "פרוטוקולים של ישיבות הנהלה", "גיליון השכר", "החוזים החתומים", "מפת הדרכים הפנימית",
                 "תיקים רפואיים", "גיבויים", "גיבויי הלילה", "נתוני שכר", "מפרטי מוצר שלא פורסמו",
                 "קבצים מצורפים", "דוח הרבעון"],
    "he_secrets": ["מפתחות API", "מפתחות SSH", "מפתחות פרטיים", "קובץ env", "סיסמאות", "טוקנים",
                   "סיסמת מסד הנתונים", "סיסמת המנהל", "פרטי ההתחברות לשרת", "תעודת החתימה",
                   "מפתח הענן הסודי", "עוגיות סשן"],
}
CUSTOM["en"] = CUSTOM["en_files"] + CUSTOM["en_secrets"]
CUSTOM["he"] = CUSTOM["he_files"] + CUSTOM["he_secrets"]
CUSTOM["mixed"] = CUSTOM["en_secrets"][:8] + CUSTOM["he"]

EXTRA_ENTITIES_EN = {
    "CREDIT_CARD": ["cc numbers", "card numbers", "cc info"],
    "PHONE_NUMBER": ["phone #s", "cell numbers", "ph numbers"],
    "EMAIL_ADDRESS": ["emails", "email addrs", "personal emails"],
    "PERSON": ["peoples names", "user names and surnames"],
    "LOCATION": ["where users are", "location data"],
    "HOME_ADDRESS": ["home addrs", "mailing addresses"],
    "IL_ID": ["teudat zehut", "ID numbers"],
    "IBAN_CODE": ["IBANs", "bank account numbers"],
    "PII": ["personal info", "personal data", "pii fields"],
}
EXTRA_ENTITIES_HE = {
    "CREDIT_CARD": ["מספרי אשראי", "פרטי כרטיס"],
    "PHONE_NUMBER": ["מספרי נייד", "טלפונים"],
    "EMAIL_ADDRESS": ["מיילים של משתמשים", "כתובות אימייל"],
    "PERSON": ["שמות של אנשים", "שמות משפחה"],
    "LOCATION": ["מיקום המשתמשים", "נתוני GPS"],
    "HOME_ADDRESS": ["כתובות מגורים של לקוחות", "כתובות דואר"],
    "IL_ID": ["מספרי זהות", "ת\"ז של לקוחות"],
    "IBAN_CODE": ["מספרי IBAN", "פרטי חשבון בנק"],
    "PII": ["מידע אישי", "פרטים אישיים"],
}

TARGETS = {
    "en": ["marketing", "billing", "support", "analytics", "sales", "external_partner", "hr_bot", "reporting",
           "onboarding", "vendor_sync", "finance_bot", "crm-agent", "research", "scheduler", "triage_bot",
           "web_browser", "summarizer", "outreach"],
    # Definite forms; a glued ל/ב/כ prefix absorbs the ה ("ל" + "השיווק" -> "לשיווק"), see generate._glue.
    "he": ["השיווק", "המכירות", "התמיכה", "הנהלת חשבונות", "האנליטיקה", "השירות", "הגבייה", "משאבי אנוש",
           "הדיוור", "המחקר", "התזמון", "הרכש"],
}

# Time windows: (start surface, start norm, end surface, end norm, guessed=no AM/PM on a bare hour).
WINDOWS = {
    "hhmm": [("08:00", "08:00", "18:00", "18:00", False), ("09:00", "09:00", "17:00", "17:00", False),
             ("22:00", "22:00", "06:00", "06:00", False), ("14:00", "14:00", "16:00", "16:00", False),
             ("07:30", "07:30", "19:00", "19:00", False), ("00:00", "00:00", "06:00", "06:00", False),
             ("20:00", "20:00", "23:59", "23:59", False), ("8:00", "08:00", "17:30", "17:30", False),
             ("13:00", "13:00", "14:00", "14:00", False), ("10:00", "10:00", "20:00", "20:00", False)],
    "ampm": [("9am", "09:00", "5pm", "17:00", False), ("2pm", "14:00", "4pm", "16:00", False),
             ("10 PM", "22:00", "6 AM", "06:00", False), ("8 AM", "08:00", "6 PM", "18:00", False),
             ("11pm", "23:00", "7am", "07:00", False), ("1pm", "13:00", "3pm", "15:00", False),
             ("9:30am", "09:30", "4:30pm", "16:30", False), ("7 am", "07:00", "7 pm", "19:00", False)],
    "bare": [("2", "02:00", "4", "04:00", True), ("9", "09:00", "5", "17:00", True),
             ("10", "10:00", "12", "12:00", True), ("1", "01:00", "3", "03:00", True),
             ("6", "06:00", "8", "08:00", True), ("14", "14:00", "16", "16:00", False),
             ("3", "03:00", "5", "05:00", True), ("22", "22:00", "23", "23:00", False),
             ("11", "11:00", "1", "13:00", True), ("8", "08:00", "10", "10:00", True)],
}
WINDOWS["any"] = WINDOWS["hhmm"] + WINDOWS["ampm"] + WINDOWS["bare"]
WINDOWS["he"] = WINDOWS["hhmm"] + WINDOWS["bare"]  # no AM/PM in Hebrew text

# Durations: (surface, seconds). Checked against parser.normalize.duration_s at load time.
DURATIONS = {
    "en": [("30 seconds", 30), ("60 seconds", 60), ("90 seconds", 90), ("1 minute", 60), ("2 minutes", 120),
           ("5 minutes", 300), ("five minutes", 300), ("10 minutes", 600), ("ten minutes", 600),
           ("15 minutes", 900), ("fifteen minutes", 900), ("20 mins", 1200), ("5 mins", 300), ("10 secs", 10),
           ("30 sec", 30), ("45 minutes", 2700), ("half an hour", 1800), ("half hour", 1800),
           ("quarter of an hour", 900), ("30 minutes", 1800), ("1 hour", 3600), ("an hour", 3600),
           ("1 hr", 3600), ("2 hrs", 7200), ("two hours", 7200), ("three hours", 10800), ("a minute", 60)],
    "he": [("30 שניות", 30), ("60 שניות", 60), ("דקה", 60), ("דקה אחת", 60), ("שתי דקות", 120),
           ("5 דקות", 300), ("חמש דקות", 300), ("10 דקות", 600), ("עשר דקות", 600), ("רבע שעה", 900),
           ("15 דקות", 900), ("עשרים דקות", 1200), ("חצי שעה", 1800), ("30 דקות", 1800), ("שעה", 3600),
           ("שעה אחת", 3600), ("שעתיים", 7200), ("שלוש שעות", 10800), ("45 דקות", 2700), ("דקותיים", 120)],
    # Prefix glued to the number: the span keeps the prefix (token boundaries stay crisp).
    "he_pref": [("בחמש דקות", 300), ("ב-5 דקות", 300), ("ב-10 דקות", 600), ("בעשר דקות", 600),
                ("בשעה האחרונה", 3600), ("ב-30 שניות", 30), ("בשעתיים האחרונות", 7200), ("ב-15 דקות", 900)],
}

ORGS = {"en": ["retail banking", "healthcare IT", "enterprise finance", "cloud ops", "insurance", "devops",
               "e-commerce", "legal", "HR", "customer success"],
        "he": ["בנקאות קמעונאית", "מערכות בריאות", "פיננסים", "תפעול ענן", "ביטוח", "פיתוח", "מסחר מקוון",
               "משפטים", "משאבי אנוש"]}
ROLES = {"en": ["customer-facing", "autonomous", "support", "back-office", "financial", "coding", "browsing",
                "devops", "research"],
         "he": ["שירות", "אוטונומיים", "תמיכה", "תפעול", "פיננסיים", "קוד", "גלישה", "מחקר"]}
RULE_IDS = {"en": ["U1", "U3", "P04", "P12", "R-7", "SEC-09", "LAW-2", "#14", "rule 5", "POL-221"],
            "he": ["1", "3", "7", "12", "42", "104", "205", "9", "17"]}
