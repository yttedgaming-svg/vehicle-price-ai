from functools import wraps
import re
import sys
import tempfile
import shutil
import subprocess
from werkzeug.utils import secure_filename
from flask import flash
import os
import pandas as pd
import joblib
from flask import Flask, render_template, request, redirect, session
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from werkzeug.security import generate_password_hash
from werkzeug.security import check_password_hash

app = Flask(__name__)
app.secret_key = "vehicle_project_secret_key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DB_PATH = os.path.join(PROJECT_DIR, "vehicle_system.db")
DATA_PATH = os.path.join(PROJECT_DIR, "data", "clean_vehicle_data.csv")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "vehicle_price_model.pkl")

# Your uploads folder is in the project root
UPLOAD_FOLDER = os.path.join(PROJECT_DIR, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
app.secret_key = "vehicle_project_secret_key"



def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect("/login")

        return f(*args, **kwargs)

    return decorated_function


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect("/login")

        if session.get("role") != "admin":
            return redirect("/customer_dashboard")

        return f(*args, **kwargs)

    return decorated_function

def get_price_result(predicted_price, listed_price):
    difference = listed_price - predicted_price
    difference_percentage = (difference / predicted_price) * 100
    abs_difference = abs(difference)

    if predicted_price >= 20000000:
        if difference > 3000000 or difference_percentage > 10:
            result = "Overpriced"
        elif difference < -3000000 or difference_percentage < -10:
            result = "Underpriced"
        else:
            result = "Fair Price"

    elif predicted_price >= 5000000:
        if difference > 500000 or difference_percentage > 7:
            result = "Overpriced"
        elif difference < -500000 or difference_percentage < -7:
            result = "Underpriced"
        else:
            result = "Fair Price"

    else:
        if difference > 300000:
            result = "Overpriced"
        elif difference < -300000:
            result = "Underpriced"
        else:
            result = "Fair Price"

    return result, difference, difference_percentage, abs_difference


@app.route("/")
def home():
    return redirect("/login")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:

        if session.get("role") == "admin":
            return redirect("/admin_dashboard")

        return redirect("/customer_dashboard")
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = get_db_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(
            user["password"],
            password
        ):
            session["user_id"] = user["user_id"]
            session["role"] = user["role"]

            if user["role"] == "admin":
                return redirect("/admin_dashboard")
            else:
                return redirect("/customer_dashboard")

        return "Invalid email or password"

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form["full_name"]
        email = request.form["email"]
        password = request.form["password"]
        # Password validation

        if len(password) < 8:
            flash("Password must be at least 8 characters long.")
            return redirect("/register")

        if not re.search(r"[A-Z]", password):
            flash("Password must contain at least one uppercase letter.")
            return redirect("/register")

        if not re.search(r"[a-z]", password):
            flash("Password must contain at least one lowercase letter.")
            return redirect("/register")

        if not re.search(r"\d", password):
            flash("Password must contain at least one number.")
            return redirect("/register")

        if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", password):
            flash("Password must contain at least one special character.")
            return redirect("/register")

        hashed_password = generate_password_hash(password)

        conn = get_db_connection()

        # Check if email already exists
        existing_user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        if existing_user:
            conn.close()
            flash("This email is already registered.")
            return redirect("/register")

        conn.execute("""
            INSERT INTO users
            (full_name, email, password, role)
            VALUES (?, ?, ?, ?)
        """, (
            full_name,
            email,
            hashed_password,
            "customer"
        ))

        conn.commit()
        conn.close()

        return redirect("/login")

    return render_template("register.html")

@app.route("/admin_dashboard")
@admin_required
def admin_dashboard():
    conn = get_db_connection()

    total_users = conn.execute(
        "SELECT COUNT(*) FROM users"
    ).fetchone()[0]

    total_checks = conn.execute(
        "SELECT COUNT(*) FROM vehicle_checks"
    ).fetchone()[0]

    avg_price = conn.execute(
        "SELECT AVG(listed_price) FROM vehicle_checks"
    ).fetchone()[0]

    conn.close()

    if avg_price is None:
        avg_price = 0

    return render_template(
        "admin_dashboard.html",
        total_users=total_users,
        total_checks=total_checks,
        avg_price=round(avg_price)
    )


@app.route("/admin/checks")
@admin_required
def admin_checks():

    search = request.args.get("search", "")

    conn = get_db_connection()

    if search:
        checks = conn.execute("""
            SELECT *
            FROM vehicle_checks
            WHERE brand LIKE ?
               OR model LIKE ?
               OR result LIKE ?
            ORDER BY check_date DESC
        """, (
            "%" + search + "%",
            "%" + search + "%",
            "%" + search + "%"
        )).fetchall()
    else:
        checks = conn.execute("""
            SELECT *
            FROM vehicle_checks
            ORDER BY check_date DESC
        """).fetchall()

    conn.close()

    return render_template(
        "admin_checks.html",
        checks=checks,
        search=search
    )


@app.route("/admin/users", methods=["GET", "POST"])
@admin_required
def admin_users():

    search = request.args.get("search", "")

    conn = get_db_connection()

    if search:
        users = conn.execute("""
            SELECT *
            FROM users
            WHERE full_name LIKE ? OR email LIKE ?
            ORDER BY user_id
        """, (
            "%" + search + "%",
            "%" + search + "%"
        )).fetchall()
    else:
        users = conn.execute("""
            SELECT *
            FROM users
            ORDER BY user_id
        """).fetchall()

    conn.close()

    return render_template(
        "admin_users.html",
        users=users,
        search=search
    )


@app.route("/admin/analytics")
@admin_required
def admin_analytics():
    conn = get_db_connection()

    total_users = conn.execute(
        "SELECT COUNT(*) FROM users"
    ).fetchone()[0]

    total_checks = conn.execute(
        "SELECT COUNT(*) FROM vehicle_checks"
    ).fetchone()[0]

    fair_count = conn.execute(
        "SELECT COUNT(*) FROM vehicle_checks WHERE result='Fair Price'"
    ).fetchone()[0]

    overpriced_count = conn.execute(
        "SELECT COUNT(*) FROM vehicle_checks WHERE result='Overpriced'"
    ).fetchone()[0]

    underpriced_count = conn.execute(
        "SELECT COUNT(*) FROM vehicle_checks WHERE result='Underpriced'"
    ).fetchone()[0]

    avg_price = conn.execute(
        "SELECT AVG(listed_price) FROM vehicle_checks"
    ).fetchone()[0]

    top_brands = conn.execute("""
        SELECT brand, COUNT(*) as total
        FROM vehicle_checks
        GROUP BY brand
        ORDER BY total DESC
        LIMIT 5
    """).fetchall()

    top_models = conn.execute("""
        SELECT model, COUNT(*) as total
        FROM vehicle_checks
        GROUP BY model
        ORDER BY total DESC
        LIMIT 5
    """).fetchall()

    brand_labels = [row["brand"] for row in top_brands]
    brand_counts = [row["total"] for row in top_brands]

    model_labels = [row["model"] for row in top_models]
    model_counts = [row["total"] for row in top_models]

    recent_checks = conn.execute("""
        SELECT
            vehicle_checks.*,
            users.full_name
        FROM vehicle_checks
        JOIN users
        ON vehicle_checks.user_id = users.user_id
        ORDER BY vehicle_checks.check_date DESC
        LIMIT 10
    """).fetchall()

    conn.close()

    if avg_price is None:
        avg_price = 0

    return render_template(
        "admin_analytics.html",
        total_users=total_users,
        total_checks=total_checks,
        fair_count=fair_count,
        overpriced_count=overpriced_count,
        underpriced_count=underpriced_count,
        avg_price=round(avg_price),
        top_brands=top_brands,
        top_models=top_models,
        brand_labels=brand_labels,
        brand_counts=brand_counts,
        model_labels=model_labels,
        model_counts=model_counts,
        recent_checks=recent_checks
    )


@app.route("/delete_user/<int:user_id>")
@admin_required
def delete_user(user_id):

    conn = get_db_connection()

    user = conn.execute(
        "SELECT * FROM users WHERE user_id=?",
        (user_id,)
    ).fetchone()

    if user and user["role"] != "admin":

        conn.execute(
            "DELETE FROM users WHERE user_id=?",
            (user_id,)
        )

        conn.commit()

    conn.close()

    return redirect("/admin/users")


@app.route("/delete_check/<int:check_id>")
@admin_required
def delete_check(check_id):

    conn = get_db_connection()

    conn.execute(
        "DELETE FROM vehicle_checks WHERE check_id=?",
        (check_id,)
    )

    conn.commit()
    conn.close()

    return redirect("/admin/checks")

@app.route("/customer_dashboard")
@login_required
def customer_dashboard():
    return render_template("customer_dashboard.html")


@app.route("/history")
@login_required
def history():
    conn = get_db_connection()

    checks = conn.execute("""
        SELECT *
        FROM vehicle_checks
        WHERE user_id = ?
        ORDER BY check_date DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    return render_template(
        "history.html",
        checks=checks
    )


@app.route("/vehicle_check", methods=["GET", "POST"])
@login_required
def vehicle_check():
    df = pd.read_csv(DATA_PATH)
    
    brands = sorted(df["Brand"].unique())

    brand_models = (
        df.groupby("Brand")["Model"]
        .unique()
        .apply(lambda x: sorted(x))
        .to_dict()
    )

    locations = sorted(df["Location"].unique())

    if request.method == "POST":
        brand = request.form["brand"]
        model = request.form["model"]
        year = int(request.form["year"])
        mileage = float(request.form["mileage"])
        location = request.form["location"]
        listed_price = float(request.form["listed_price"])

        ml_model = joblib.load(MODEL_PATH)

        input_data = pd.DataFrame({
            "Brand": [brand],
            "Model": [model],
            "Year": [year],
            "Mileage": [mileage],
            "Location": [location]
        })

        predicted_price = ml_model.predict(input_data)[0]

        result, difference, difference_percentage, abs_difference = get_price_result(
            predicted_price,
            listed_price
        )

        check_date = datetime.now(
            ZoneInfo("Asia/Colombo")
        ).strftime("%Y-%m-%d %H:%M:%S")

        conn = get_db_connection()

        conn.execute("""
        INSERT INTO vehicle_checks
        (
            user_id,
            brand,
            model,
            year,
            mileage,
            location,
            listed_price,
            predicted_price,
            difference_percentage,
            result,
            check_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session["user_id"],
            brand,
            model,
            year,
            mileage,
            location,
            listed_price,
            predicted_price,
            difference_percentage,
            result,
            check_date
        ))

        conn.commit()
        conn.close()

        return render_template(
            "result.html",
            brand=brand,
            model=model,
            year=year,
            mileage=round(mileage),
            location=location,
            predicted_price=predicted_price,
            listed_price=listed_price,
            abs_difference=abs_difference,
            difference_percentage=round(difference_percentage, 2),
            result=result
        )

    return render_template(
        "vehicle_check.html",
        brands=brands,
        brand_models=brand_models,
        locations=locations
    )


@app.route("/upload_dataset", methods=["POST"])
@admin_required
def upload_dataset():

    if "dataset" not in request.files:
        flash("No file selected.")
        return redirect("/admin_dashboard")

    file = request.files["dataset"]

    if file.filename == "":
        flash("Please choose a dataset.")
        return redirect("/admin_dashboard")

    filename = secure_filename(file.filename)

    upload_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    print(upload_path)
    print(os.path.exists(app.config["UPLOAD_FOLDER"]))
    print(app.config["UPLOAD_FOLDER"])
    print(upload_path)
    file.save(upload_path)

    try:

        # Replace the project's raw dataset
        raw_dataset_path = os.path.join(
            PROJECT_DIR,
            "data",
            "raw_vehicle_data.csv.xlsx"
        )

        shutil.copy(upload_path, raw_dataset_path)

        # Automatically clean the uploaded dataset
        subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "data_cleaning.py")],
            check=True
        )

        # Read the cleaned dataset
        clean_dataset_path = os.path.join(
            PROJECT_DIR,
            "data",
            "clean_vehicle_data.csv"
        )

        df = pd.read_csv(clean_dataset_path)

        total_records = len(df)
        total_brands = df["Brand"].nunique()
        total_models = df["Model"].nunique()
        duplicates = df.duplicated().sum()
        missing_values = df.isnull().sum().sum()

        # Save cleaned dataset path in session
        session["uploaded_dataset"] = clean_dataset_path

        return render_template(
            "dataset_validation.html",
            total_records=total_records,
            total_brands=total_brands,
            total_models=total_models,
            duplicates=duplicates,
            missing_values=missing_values
        )

    except Exception as e:

        flash(f"Dataset validation failed: {e}")
        return redirect("/admin_dashboard")
    

@app.route("/train_uploaded_dataset", methods=["POST"])
@admin_required
def train_uploaded_dataset():

    try:

        upload_path = session.get("uploaded_dataset")

        if not upload_path:
            flash("No uploaded dataset found.")
            return redirect("/admin_dashboard")

        # Replace the existing raw dataset
        raw_dataset_path = os.path.join(
            PROJECT_DIR,
            "data",
            "raw_vehicle_data.csv.xlsx"
        )

        shutil.copy(upload_path, raw_dataset_path)


        # Retrain AI model
        subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "train_model.py")],
            check=True
        )

        # Load training metrics
        metrics = joblib.load(
            os.path.join(
                PROJECT_DIR,
                "models",
                "training_metrics.pkl"
            )
        )

        # Remove uploaded dataset from session
        session.pop("uploaded_dataset", None)

        # Show training summary page
        return render_template(
            "training_complete.html",

            total_records=metrics["total_records"],
            total_brands=metrics["total_brands"],
            total_models=metrics["total_models"],

            mae=f"{metrics['mae']:,.0f}",
            rmse=f"{metrics['rmse']:,.0f}",
            r2=metrics["r2"]
        )

    except Exception as e:

        flash(f"❌ Training failed: {e}")

        return redirect("/admin_dashboard")


@app.route("/logout")
def logout():

    session.clear()

    response = redirect("/login")

    response.headers["Cache-Control"] = "no-store"

    return response

@app.after_request
def add_header(response):

    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response

if __name__ == "__main__":
    app.run(debug=True)

