# Deploying the app on Streamlit Community Cloud

A step-by-step guide for a group member. It is free and takes about 15 minutes. You need a GitHub account and a Streamlit Community Cloud account (you sign in to it with GitHub).

## 1. Put the files in a public GitHub repository

1. Sign in to https://github.com, click **+** (upper-right corner), then **New repository**.
2. **Repository name:** `fm2270-education-savings`. Choose **Public**. Do not add a README, a .gitignore or a licence: the files below already include them. Click **Create repository**.
3. On the empty repository page, click **uploading an existing file** (or **Add file → Upload files**).
4. Drag into the upload area everything inside the project folder: `app.py`, `engine.py`, `requirements.txt`, `README.md`, `DEPLOY.md`, `.gitignore` and the folders `.streamlit`, `assets` and `data`. Drag the contents, not the folder itself.
   - The names that start with a dot are hidden on a Mac. In Finder, press **Cmd + Shift + .** to show them before you select everything.
   - Check that the list on the page includes `.streamlit/config.toml`, `data/snapshot_monthly.csv` and `data/reproducibility.json`.
5. Click **Commit changes**.
6. If `.streamlit/config.toml` is missing after the upload, click **Add file → Create new file**, type `.streamlit/config.toml` as the name, paste the contents of that file and click **Commit changes**. Without it the app works, but with Streamlit's default colours.

The repository must stay **public**: the graders open it.

## 2. Sign in to Streamlit Community Cloud

Go to https://share.streamlit.io, click **Continue to sign-in**, then **Continue with GitHub**. The first time, expect these steps (as of November 2026):

1. GitHub asks you to authorise **Streamlit Community Cloud** (read-only access to your email address).
2. Streamlit emails you a verification code: type it in.
3. GitHub asks you to authorise **Streamlit** with wider permissions: public repositories, repository webhooks, Codespaces and read-only access to your organisations. Streamlit needs them to read the repository and to redeploy the app after every change. You do not need to grant access to any organisation. GitHub may ask you to confirm with your passkey or authenticator.
4. Streamlit shows a short **Set up your account** form (name, email, role, country). Submitting it accepts the Streamlit Community Cloud terms.

## 3. Create the app

1. Click **Create app** in the upper-right corner. When asked "Do you already have an app?", click **Yup, I have an app** (or open https://share.streamlit.io/deploy directly).
2. Fill in the fields:
   - **Repository:** `<your-username>/fm2270-education-savings`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL** (custom subdomain): `fm2270-education-savings`, which gives https://fm2270-education-savings.streamlit.app. If Streamlit says the name is taken, see section 6.

   After you type the repository, Streamlit fills in the other fields by itself (a `streamlit_app.py` file and a random subdomain). Select each field's text and replace it, otherwise what you type is added to the old text.
3. Click **Advanced settings**, set **Python version** to **3.11** and click **Save**. The default is the newest version; the pinned packages in `requirements.txt` were tested on 3.11. No secrets are needed. This setting matters: after deploying, the Python version can only be changed by deleting the app and deploying it again.
4. Click **Deploy**.

## 4. Wait for the first start

Streamlit installs the packages from `requirements.txt` (a few minutes; the log is shown beside the app) and then starts the app. The first visit downloads the market data, which takes about 10 seconds.

## 5. Check that it works

With the default inputs (start year 2010, two children aged 6 and 4, Balanced, goal EUR 30,000, *Find my contribution* at 80%):

- the **Child 1** tab shows a contribution needed of EUR 200 a month, EUR 43,078 at the first instalment and "Goal reached"; its statistics show a compound return of 6.4% a year, volatility 5.9% and a Sharpe ratio of 1.02;
- the **Reproducibility check** at the bottom of the page shows a green tick: "Identical to the notebook".

If a grey banner says **"Using the saved data snapshot"**, the live download did not work on the server (Yahoo Finance sometimes blocks cloud servers). This is expected behaviour: the app then uses the copy of the same data in `data/`, and the numbers do not change.

## 6. If the app URL is different

A subdomain belongs to one app at a time. If `fm2270-education-savings` is taken, deploy with another name for now and change it later in the app's **Settings → General → App URL**, once the name is free.

The links appear in several places. If the final app URL or repository address differs from the ones in this guide, update it in:

- `app.py` (`APP_URL` and `REPO_URL`, at the top of the file);
- `README.md`;
- the notebook, Section 7 "App and GitHub links", and the prospectus (cover and page 7).

## 7. After deployment

- **Updates.** Every new commit on `main` (for example a file edited on github.com) redeploys the app automatically.
- **Sleep.** An app with no visits for 12 hours goes to sleep. Whoever opens it next sees a button, **"Yes, get this app back up!"**, and the app restarts in about a minute. Open the app shortly before it is graded.
- **Memory.** Community Cloud gives each app at least 690 MB. This app runs one simulation at a time and keeps only small summaries in its cache; measured locally, its peak was below 400 MB.

## Troubleshooting

- **The installation fails.** Check that the Python version is 3.11. If it is not, delete the app and deploy it again with 3.11, reusing the same subdomain.
- **The app shows an error.** Open **Manage app** (lower-right corner of the app) to read the logs, then **Reboot app** from the same menu.
- **The numbers differ from the notebook.** Open the Reproducibility check: it lists every difference and says whether it comes from the data or from a changed `engine.py`.
