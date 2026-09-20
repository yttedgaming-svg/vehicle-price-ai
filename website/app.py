from functools import wraps
import re
import sys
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

from dataset_utils import (
    load_vehicle_file,
    clean_vehicle_dataframe
)


app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "vehicle_project_dev_secret_key"
)

# ============================================================
# SESSION SECURITY CONFIGURATION
# ============================================================

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = False

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    BASE_DIR
)

DB_PATH = os.path.join(
    PROJECT_DIR,
    "vehicle_system.db"
)

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "clean_vehicle_data.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "vehicle_price_model.pkl"
)

METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "training_metrics.pkl"
)


# ============================================================
# UPLOAD FOLDER
# ============================================================

UPLOAD_FOLDER = os.path.join(
    PROJECT_DIR,
    "uploads"
)

CANDIDATE_DATA_PATH = os.path.join(
    UPLOAD_FOLDER,
    "candidate_clean_vehicle_data.csv"
)

CANDIDATE_MODEL_PATH = os.path.join(
    UPLOAD_FOLDER,
    "candidate_vehicle_price_model.pkl"
)

CANDIDATE_METRICS_PATH = os.path.join(
    UPLOAD_FOLDER,
    "candidate_training_metrics.pkl"
)

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = (
    UPLOAD_FOLDER
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    conn.row_factory = sqlite3.Row

    return conn


# ============================================================
# LOGIN PROTECTION
# ============================================================

def login_required(f):

    @wraps(f)
    def decorated_function(
        *args,
        **kwargs
    ):

        if "user_id" not in session:

            return redirect(
                "/login"
            )

        return f(
            *args,
            **kwargs
        )

    return decorated_function


# ============================================================
# ADMIN PROTECTION
# ============================================================

def admin_required(f):

    @wraps(f)
    def decorated_function(
        *args,
        **kwargs
    ):

        if "user_id" not in session:

            return redirect(
                "/login"
            )

        if session.get("role") != "admin":

            return redirect(
                "/customer_dashboard"
            )

        return f(
            *args,
            **kwargs
        )

    return decorated_function


# ============================================================
# LOAD TRAINING METRICS
# ============================================================

def load_training_metrics():

    if not os.path.exists(
        METRICS_PATH
    ):

        return {}

    try:

        return joblib.load(
            METRICS_PATH
        )

    except Exception as e:

        print(
            f"Could not load training metrics: {e}"
        )

        return {}


# ============================================================
# GET DATA-DRIVEN FAIRNESS TOLERANCE
# ============================================================

def get_fairness_tolerance(
    predicted_price
):

    metrics = (
        load_training_metrics()
    )

    thresholds = metrics.get(
        "fairness_thresholds",
        {}
    )


    if predicted_price < 5_000_000:

        band_key = (
            "below_5m"
        )

        fallback = (
            500_000
        )


    elif predicted_price < 20_000_000:

        band_key = (
            "5m_to_20m"
        )

        fallback = (
            800_000
        )


    else:

        band_key = (
            "20m_and_above"
        )

        fallback = (
            4_500_000
        )


    details = thresholds.get(
        band_key,
        {}
    )


    tolerance = float(
        details.get(
            "tolerance_lkr",
            fallback
        )
    )


    return (
        band_key,
        tolerance
    )


# ============================================================
# FAIR PRICE CLASSIFICATION
# ============================================================

def get_price_result(
    predicted_price,
    listed_price
):

    difference = (
        listed_price
        -
        predicted_price
    )


    if predicted_price:

        difference_percentage = (
            difference
            /
            predicted_price
        ) * 100

    else:

        difference_percentage = 0


    abs_difference = abs(
        difference
    )


    (
        band_key,
        tolerance

    ) = get_fairness_tolerance(
        predicted_price
    )


    if difference > tolerance:

        result = (
            "Overpriced"
        )


    elif difference < -tolerance:

        result = (
            "Underpriced"
        )


    else:

        result = (
            "Fair Price"
        )


    return (
        result,
        difference,
        difference_percentage,
        abs_difference,
        tolerance,
        band_key
    )


# ============================================================
# VEHICLE INPUT VALIDATION
# ============================================================

def validate_vehicle_input(
    form,
    df
):

    errors = []


    brand = form.get(
        "brand",
        ""
    ).strip()

    model = form.get(
        "model",
        ""
    ).strip()

    location = form.get(
        "location",
        ""
    ).strip()


    try:

        year = int(
            form.get(
                "year",
                ""
            )
        )

    except (TypeError, ValueError):

        year = None

        errors.append(
            "Manufactured year must be a valid whole number."
        )


    try:

        mileage = float(
            form.get(
                "mileage",
                ""
            )
        )

    except (TypeError, ValueError):

        mileage = None

        errors.append(
            "Mileage must be a valid number."
        )


    try:

        listed_price = float(
            form.get(
                "listed_price",
                ""
            )
        )

    except (TypeError, ValueError):

        listed_price = None

        errors.append(
            "Listed price must be a valid number."
        )


    valid_brands = set(
        df["Brand"]
        .dropna()
        .astype(str)
    )

    valid_locations = set(
        df["Location"]
        .dropna()
        .astype(str)
    )


    if brand not in valid_brands:

        errors.append(
            "Please select a valid vehicle brand."
        )

    else:

        valid_models = set(
            df.loc[
                df["Brand"].astype(str)
                == brand,
                "Model"
            ]
            .dropna()
            .astype(str)
        )

        if model not in valid_models:

            errors.append(
                "Please select a model that belongs to the selected brand."
            )


    if location not in valid_locations:

        errors.append(
            "Please select a valid location."
        )


    current_year = datetime.now(
        ZoneInfo(
            "Asia/Colombo"
        )
    ).year


    if year is not None:

        if not (
            1970
            <= year
            <= current_year
        ):

            errors.append(
                f"Manufactured year must be between 1970 and {current_year}."
            )


    if mileage is not None:

        if not (
            0
            <= mileage
            <= 1_000_000
        ):

            errors.append(
                "Mileage must be between 0 and 1,000,000 km."
            )


    if listed_price is not None:

        if not (
            500_000
            <= listed_price
            <= 250_000_000
        ):

            errors.append(
                "Listed price must be between Rs. 500,000 and Rs. 250,000,000."
            )


    return (
        errors,
        brand,
        model,
        year,
        mileage,
        location,
        listed_price
    )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return redirect(
        "/login"
    )


# ============================================================
# LOGIN
# ============================================================

@app.route(
    "/login",
    methods=[
        "GET",
        "POST"
    ]
)
def login():

    if "user_id" in session:

        if session.get(
            "role"
        ) == "admin":

            return redirect(
                "/admin_dashboard"
            )

        return redirect(
            "/customer_dashboard"
        )


    if request.method == "POST":

        email = request.form[
            "email"
        ]

        password = request.form[
            "password"
        ]


        conn = (
            get_db_connection()
        )


        user = conn.execute(
            """
            SELECT *
            FROM users
            WHERE email = ?
            """,
            (
                email,
            )
        ).fetchone()

        conn.close()


        if user and check_password_hash(
            user["password"],
            password
        ):

            session[
                "user_id"
            ] = user[
                "user_id"
            ]

            session[
                "role"
            ] = user[
                "role"
            ]


            if user[
                "role"
            ] == "admin":

                return redirect(
                    "/admin_dashboard"
                )

            else:

                return redirect(
                    "/customer_dashboard"
                )


        flash("Invalid email or password.")
        return redirect("/login")

    return render_template(
        "login.html"
    )


# ============================================================
# REGISTER
# ============================================================

@app.route(
    "/register",
    methods=[
        "GET",
        "POST"
    ]
)
def register():

    if request.method == "POST":

        full_name = request.form[
            "full_name"
        ]

        email = request.form[
            "email"
        ]

        password = request.form[
            "password"
        ]


        if len(password) < 8:

            flash(
                "Password must be at least 8 characters long."
            )

            return redirect(
                "/register"
            )


        if not re.search(
            r"[A-Z]",
            password
        ):

            flash(
                "Password must contain at least one uppercase letter."
            )

            return redirect(
                "/register"
            )


        if not re.search(
            r"[a-z]",
            password
        ):

            flash(
                "Password must contain at least one lowercase letter."
            )

            return redirect(
                "/register"
            )


        if not re.search(
            r"\d",
            password
        ):

            flash(
                "Password must contain at least one number."
            )

            return redirect(
                "/register"
            )


        if not re.search(
            r"[!@#$%^&*(),.?\":{}|<>]",
            password
        ):

            flash(
                "Password must contain at least one special character."
            )

            return redirect(
                "/register"
            )


        hashed_password = (
            generate_password_hash(
                password
            )
        )


        conn = (
            get_db_connection()
        )


        existing_user = (
            conn.execute(
                """
                SELECT *
                FROM users
                WHERE email = ?
                """,
                (
                    email,
                )
            ).fetchone()
        )


        if existing_user:

            conn.close()

            flash(
                "This email is already registered."
            )

            return redirect(
                "/register"
            )


        conn.execute(
            """
            INSERT INTO users
            (
                full_name,
                email,
                password,
                role
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                full_name,
                email,
                hashed_password,
                "customer"
            )
        )


        conn.commit()

        conn.close()


        return redirect(
            "/login"
        )


    return render_template(
        "register.html"
    )


# ============================================================
# ADMIN DASHBOARD
# ============================================================

@app.route(
    "/admin_dashboard"
)
@admin_required
def admin_dashboard():

    conn = (
        get_db_connection()
    )


    total_users = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM users
            """
        ).fetchone()[0]
    )


    total_checks = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM vehicle_checks
            """
        ).fetchone()[0]
    )


    avg_price = (
        conn.execute(
            """
            SELECT AVG(listed_price)
            FROM vehicle_checks
            """
        ).fetchone()[0]
    )


    conn.close()


    if avg_price is None:

        avg_price = 0


    # ============================================================
    # LOAD ACTIVE MACHINE LEARNING MODEL METRICS
    # ============================================================

    metrics = load_training_metrics()


    fairness_thresholds = metrics.get(
        "fairness_thresholds",
        {}
    )


    below_5m = fairness_thresholds.get(
        "below_5m",
        {}
    )


    middle_band = fairness_thresholds.get(
        "5m_to_20m",
        {}
    )


    above_20m = fairness_thresholds.get(
        "20m_and_above",
        {}
    )


    return render_template(
        "admin_dashboard.html",

        total_users=total_users,

        total_checks=total_checks,

        avg_price=round(
            avg_price
        ),

        metrics=metrics,

        below_5m=below_5m,

        middle_band=middle_band,

        above_20m=above_20m
    )

# ============================================================
# ADMIN - VEHICLE CHECK RECORDS
# ============================================================

@app.route(
    "/admin/checks"
)
@admin_required
def admin_checks():

    search = request.args.get(
        "search",
        ""
    )


    conn = (
        get_db_connection()
    )


    if search:

        checks = conn.execute(
            """
            SELECT *
            FROM vehicle_checks
            WHERE brand LIKE ?
               OR model LIKE ?
               OR result LIKE ?
            ORDER BY check_date DESC
            """,
            (
                "%" + search + "%",
                "%" + search + "%",
                "%" + search + "%"
            )
        ).fetchall()


    else:

        checks = conn.execute(
            """
            SELECT *
            FROM vehicle_checks
            ORDER BY check_date DESC
            """
        ).fetchall()


    conn.close()


    return render_template(
        "admin_checks.html",
        checks=checks,
        search=search
    )


# ============================================================
# ADMIN - USERS
# ============================================================

@app.route(
    "/admin/users",
    methods=[
        "GET",
        "POST"
    ]
)
@admin_required
def admin_users():

    search = request.args.get(
        "search",
        ""
    )


    conn = (
        get_db_connection()
    )


    if search:

        users = conn.execute(
            """
            SELECT *
            FROM users
            WHERE full_name LIKE ?
               OR email LIKE ?
            ORDER BY user_id
            """,
            (
                "%" + search + "%",
                "%" + search + "%"
            )
        ).fetchall()


    else:

        users = conn.execute(
            """
            SELECT *
            FROM users
            ORDER BY user_id
            """
        ).fetchall()


    conn.close()


    return render_template(
        "admin_users.html",
        users=users,
        search=search
    )


# ============================================================
# ADMIN ANALYTICS
# ============================================================

@app.route(
    "/admin/analytics"
)
@admin_required
def admin_analytics():

    conn = (
        get_db_connection()
    )


    total_users = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM users
            """
        ).fetchone()[0]
    )


    total_checks = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM vehicle_checks
            """
        ).fetchone()[0]
    )


    fair_count = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM vehicle_checks
            WHERE result='Fair Price'
            """
        ).fetchone()[0]
    )


    overpriced_count = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM vehicle_checks
            WHERE result='Overpriced'
            """
        ).fetchone()[0]
    )


    underpriced_count = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM vehicle_checks
            WHERE result='Underpriced'
            """
        ).fetchone()[0]
    )


    avg_price = (
        conn.execute(
            """
            SELECT AVG(listed_price)
            FROM vehicle_checks
            """
        ).fetchone()[0]
    )


    top_brands = (
        conn.execute(
            """
            SELECT
                brand,
                COUNT(*) AS total
            FROM vehicle_checks
            GROUP BY brand
            ORDER BY total DESC
            LIMIT 5
            """
        ).fetchall()
    )


    top_models = (
        conn.execute(
            """
            SELECT
                model,
                COUNT(*) AS total
            FROM vehicle_checks
            GROUP BY model
            ORDER BY total DESC
            LIMIT 5
            """
        ).fetchall()
    )


    brand_labels = [
        row["brand"]
        for row in top_brands
    ]

    brand_counts = [
        row["total"]
        for row in top_brands
    ]


    model_labels = [
        row["model"]
        for row in top_models
    ]

    model_counts = [
        row["total"]
        for row in top_models
    ]


    recent_checks = (
        conn.execute(
            """
            SELECT
                vehicle_checks.*,
                users.full_name
            FROM vehicle_checks

            JOIN users
            ON vehicle_checks.user_id
            =
            users.user_id

            ORDER BY vehicle_checks.check_date DESC

            LIMIT 10
            """
        ).fetchall()
    )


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

        avg_price=round(
            avg_price
        ),

        top_brands=top_brands,

        top_models=top_models,

        brand_labels=brand_labels,

        brand_counts=brand_counts,

        model_labels=model_labels,

        model_counts=model_counts,

        recent_checks=recent_checks
    )



# ============================================================
# DELETE USER
# ============================================================

@app.route(
    "/delete_user/<int:user_id>",
    methods=["POST"]
)
@admin_required
def delete_user(
    user_id
):

    conn = (
        get_db_connection()
    )


    user = (
        conn.execute(
            """
            SELECT *
            FROM users
            WHERE user_id = ?
            """,
            (
                user_id,
            )
        ).fetchone()
    )


    if user and (
        user["role"]
        !=
        "admin"
    ):

        conn.execute(
            """
            DELETE FROM users
            WHERE user_id = ?
            """,
            (
                user_id,
            )
        )

        conn.commit()


    conn.close()


    return redirect(
        "/admin/users"
    )


# ============================================================
# DELETE VEHICLE CHECK
# ============================================================

@app.route(
    "/delete_check/<int:check_id>",
    methods=["POST"]
)
@admin_required
def delete_check(
    check_id
):

    conn = (
        get_db_connection()
    )


    conn.execute(
        """
        DELETE FROM vehicle_checks
        WHERE check_id = ?
        """,
        (
            check_id,
        )
    )


    conn.commit()

    conn.close()


    return redirect(
        "/admin/checks"
    )


# ============================================================
# CUSTOMER DASHBOARD
# ============================================================

@app.route(
    "/customer_dashboard"
)
@login_required
def customer_dashboard():

    return render_template(
        "customer_dashboard.html"
    )


# ============================================================
# CUSTOMER PREDICTION HISTORY
# ============================================================

@app.route(
    "/history"
)
@login_required
def history():

    conn = (
        get_db_connection()
    )


    checks = conn.execute(
        """
        SELECT *
        FROM vehicle_checks

        WHERE user_id = ?

        ORDER BY check_date DESC
        """,
        (
            session[
                "user_id"
            ],
        )
    ).fetchall()


    conn.close()


    return render_template(
        "history.html",
        checks=checks
    )


# ============================================================
# VEHICLE PRICE CHECK
# ============================================================

@app.route(
    "/vehicle_check",
    methods=[
        "GET",
        "POST"
    ]
)
@login_required
def vehicle_check():

    df = pd.read_csv(
        DATA_PATH
    )


    brands = sorted(
        df["Brand"].unique()
    )


    brand_models = (
        df.groupby(
            "Brand"
        )["Model"]
        .unique()
        .apply(
            lambda x:
            sorted(x)
        )
        .to_dict()
    )


    locations = sorted(
        df["Location"].unique()
    )


    if request.method == "POST":

        (
            errors,
            brand,
            model,
            year,
            mileage,
            location,
            listed_price

        ) = validate_vehicle_input(
            request.form,
            df
        )


        if errors:

            for error in errors:

                flash(
                    error
                )


            return render_template(
                "vehicle_check.html",

                brands=brands,

                brand_models=brand_models,

                locations=locations

            ), 400


        ml_model = joblib.load(
            MODEL_PATH
        )


        input_data = (
            pd.DataFrame(
                {
                    "Brand": [
                        brand
                    ],

                    "Model": [
                        model
                    ],

                    "Year": [
                        year
                    ],

                    "Mileage": [
                        mileage
                    ],

                    "Location": [
                        location
                    ]
                }
            )
        )


        predicted_price = (
            ml_model.predict(
                input_data
            )[0]
        )


        (
            result,

            difference,

            difference_percentage,

            abs_difference,

            tolerance,

            price_band

        ) = get_price_result(
            predicted_price,
            listed_price
        )


        check_date = datetime.now(
            ZoneInfo(
                "Asia/Colombo"
            )
        ).strftime(
            "%Y-%m-%d %H:%M:%S"
        )


        conn = (
            get_db_connection()
        )


        conn.execute(
            """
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

            VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session[
                    "user_id"
                ],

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
        )


        conn.commit()

        conn.close()


        return render_template(
            "result.html",

            brand=brand,

            model=model,

            year=year,

            mileage=round(
                mileage
            ),

            location=location,

            predicted_price=predicted_price,

            listed_price=listed_price,

            difference=difference,

            abs_difference=abs_difference,

            difference_percentage=round(
                difference_percentage,
                2
            ),

            result=result,

            fairness_tolerance=tolerance,

            price_band=price_band
        )


    return render_template(
        "vehicle_check.html",

        brands=brands,

        brand_models=brand_models,

        locations=locations
    )


# ============================================================
# DATASET UPLOAD - CANDIDATE VALIDATION
# ============================================================

@app.route(
    "/upload_dataset",
    methods=[
        "POST"
    ]
)
@admin_required
def upload_dataset():

    if "dataset" not in request.files:

        flash(
            "No file selected."
        )

        return redirect(
            "/admin_dashboard"
        )


    file = request.files[
        "dataset"
    ]


    if file.filename == "":

        flash(
            "Please choose a dataset."
        )

        return redirect(
            "/admin_dashboard"
        )


    filename = secure_filename(
        file.filename
    )


    extension = os.path.splitext(
        filename
    )[1].lower()


    if extension not in {
        ".csv",
        ".xlsx",
        ".xls"
    }:

        flash(
            "Unsupported dataset format. Please upload CSV or Excel (.xlsx/.xls)."
        )

        return redirect(
            "/admin_dashboard"
        )


    upload_path = os.path.join(
        app.config[
            "UPLOAD_FOLDER"
        ],
        filename
    )


    file.save(
        upload_path
    )


    try:

        raw_df = load_vehicle_file(
            upload_path
        )


        (
            clean_df,
            report

        ) = clean_vehicle_dataframe(
            raw_df
        )


        clean_df.to_csv(
            CANDIDATE_DATA_PATH,
            index=False
        )


        session[
            "candidate_dataset_ready"
        ] = True


        session.pop(
            "candidate_model_ready",
            None
        )


        return render_template(
            "dataset_validation.html",

            original_records=
                report[
                    "original_records"
                ],

            total_records=
                report[
                    "clean_records"
                ],

            removed_records=
                report[
                    "removed_records"
                ],

            total_brands=
                report[
                    "total_brands"
                ],

            total_models=
                report[
                    "total_models"
                ],

            total_locations=
                report[
                    "total_locations"
                ],

            duplicates=
                report[
                    "duplicates_removed"
                ],

            missing_values=
                report[
                    "missing_values"
                ]
        )


    except Exception as e:

        session.pop(
            "candidate_dataset_ready",
            None
        )

        session.pop(
            "candidate_model_ready",
            None
        )


        flash(
            f"Dataset validation failed: {e}"
        )


        return redirect(
            "/admin_dashboard"
        )


# ============================================================
# TRAIN CANDIDATE DATASET
# ============================================================

@app.route(
    "/train_uploaded_dataset",
    methods=[
        "POST"
    ]
)
@admin_required
def train_uploaded_dataset():

    if (
        not session.get(
            "candidate_dataset_ready"
        )
        or
        not os.path.exists(
            CANDIDATE_DATA_PATH
        )
    ):

        flash(
            "No validated candidate dataset was found."
        )


        return redirect(
            "/admin_dashboard"
        )


    try:

        subprocess.run(
            [
                sys.executable,

                os.path.join(
                    PROJECT_DIR,
                    "train_candidate.py"
                ),

                "--data",
                CANDIDATE_DATA_PATH,

                "--model-out",
                CANDIDATE_MODEL_PATH,

                "--metrics-out",
                CANDIDATE_METRICS_PATH
            ],

            check=True,

            cwd=PROJECT_DIR
        )


        candidate_metrics = joblib.load(
            CANDIDATE_METRICS_PATH
        )


        current_metrics = (
            load_training_metrics()
        )


        session[
            "candidate_model_ready"
        ] = True


        return render_template(
            "training_review.html",

            candidate=
                candidate_metrics,

            current=
                current_metrics
        )


    except Exception as e:

        session.pop(
            "candidate_model_ready",
            None
        )


        flash(
            f"Candidate training failed: {e}"
        )


        return redirect(
            "/admin_dashboard"
        )


# ============================================================
# ACTIVATE CANDIDATE MODEL
# ============================================================

@app.route(
    "/activate_candidate_model",
    methods=[
        "POST"
    ]
)
@admin_required
def activate_candidate_model():

    if not session.get(
        "candidate_model_ready"
    ):

        flash(
            "No trained candidate model is ready for activation."
        )


        return redirect(
            "/admin_dashboard"
        )


    required_paths = [
        CANDIDATE_DATA_PATH,
        CANDIDATE_MODEL_PATH,
        CANDIDATE_METRICS_PATH
    ]


    if not all(
        os.path.exists(path)
        for path in required_paths
    ):

        flash(
            "Candidate model files are incomplete. The current model was not changed."
        )


        return redirect(
            "/admin_dashboard"
        )


    try:

        backup_dir = os.path.join(
            PROJECT_DIR,
            "backups",

            datetime.now(
                ZoneInfo(
                    "Asia/Colombo"
                )
            ).strftime(
                "%Y%m%d_%H%M%S"
            )
        )


        os.makedirs(
            backup_dir,
            exist_ok=True
        )


        if os.path.exists(
            DATA_PATH
        ):

            shutil.copy2(
                DATA_PATH,

                os.path.join(
                    backup_dir,
                    "clean_vehicle_data.csv"
                )
            )


        if os.path.exists(
            MODEL_PATH
        ):

            shutil.copy2(
                MODEL_PATH,

                os.path.join(
                    backup_dir,
                    "vehicle_price_model.pkl"
                )
            )


        if os.path.exists(
            METRICS_PATH
        ):

            shutil.copy2(
                METRICS_PATH,

                os.path.join(
                    backup_dir,
                    "training_metrics.pkl"
                )
            )


        shutil.copy2(
            CANDIDATE_DATA_PATH,
            DATA_PATH
        )


        shutil.copy2(
            CANDIDATE_MODEL_PATH,
            MODEL_PATH
        )


        shutil.copy2(
            CANDIDATE_METRICS_PATH,
            METRICS_PATH
        )


        metrics = (
            load_training_metrics()
        )


        session.pop(
            "candidate_dataset_ready",
            None
        )


        session.pop(
            "candidate_model_ready",
            None
        )


        flash(
            "Candidate model activated successfully. The previous active model was backed up."
        )


        return render_template(
            "training_complete.html",

            total_records=
                metrics[
                    "total_records"
                ],

            total_brands=
                metrics[
                    "total_brands"
                ],

            total_models=
                metrics[
                    "total_models"
                ],

            mae=
                f"{metrics['mae']:,.0f}",

            rmse=
                f"{metrics['rmse']:,.0f}",

            r2=
                metrics[
                    "r2"
                ],

            trained_at=
                metrics.get(
                    "trained_at",
                    "Not recorded"
                )
        )


    except Exception as e:

        flash(
            f"Activation failed: {e}"
        )


        return redirect(
            "/admin_dashboard"
        )


# ============================================================
# REJECT CANDIDATE MODEL
# ============================================================

@app.route(
    "/reject_candidate_model",
    methods=[
        "POST"
    ]
)
@admin_required
def reject_candidate_model():

    candidate_files = [
        CANDIDATE_DATA_PATH,
        CANDIDATE_MODEL_PATH,
        CANDIDATE_METRICS_PATH
    ]


    for path in candidate_files:

        if os.path.exists(
            path
        ):

            os.remove(
                path
            )


    session.pop(
        "candidate_dataset_ready",
        None
    )


    session.pop(
        "candidate_model_ready",
        None
    )


    flash(
        "Candidate model rejected. The current active model and dataset were kept unchanged."
    )


    return redirect(
        "/admin_dashboard"
    )


# ============================================================
# LOGOUT
# ============================================================

@app.route(
    "/logout"
)
def logout():

    session.clear()


    response = redirect(
        "/login"
    )


    response.headers[
        "Cache-Control"
    ] = "no-store"


    return response


# ============================================================
# PREVENT CACHE
# ============================================================

@app.after_request
def add_header(
    response
):

    response.headers[
        "Cache-Control"
    ] = (
        "no-store, no-cache, "
        "must-revalidate, max-age=0"
    )

    response.headers[
        "Pragma"
    ] = "no-cache"

    response.headers[
        "Expires"
    ] = "0"


    return response


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=False
    )