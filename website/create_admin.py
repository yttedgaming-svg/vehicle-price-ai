import sqlite3

conn = sqlite3.connect("vehicle_system.db")

cursor = conn.cursor()

cursor.execute("""
INSERT INTO users (
    full_name,
    email,
    password,
    role
)
VALUES (?, ?, ?, ?)
""", (
    "System Administrator",
    "admin@vehicle.com",
    "admin123",
    "admin"
))

conn.commit()
conn.close()

print("Admin account created successfully")