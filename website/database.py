import sqlite3

conn = sqlite3.connect("vehicle_system.db")

cursor = conn.cursor()

# Users table
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'customer'
)
""")

# Vehicle Checks table
cursor.execute("""
CREATE TABLE IF NOT EXISTS vehicle_checks (
    check_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    brand TEXT,
    model TEXT,
    year INTEGER,
    mileage REAL,
    location TEXT,
    listed_price REAL,
    predicted_price REAL,
    difference_percentage REAL,
    result TEXT,
    check_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()
conn.close()

print("Database Created Successfully")