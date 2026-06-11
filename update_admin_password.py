import sqlite3

hashed_password = "scrypt:32768:8:1$1K26C03yxAKlS1I6$7105e662034473506347974dad84736a58da05d60d437f033d309c3f98bae7259e1ce0128e1ef7393eca93536eecaffa4092611ec0a6f3c77d9e114273ef4a54"

conn = sqlite3.connect("vehicle_system.db")
cursor = conn.cursor()

cursor.execute("""
UPDATE users
SET password = ?
WHERE email = ?
""", (
    hashed_password,
    "admin@vehicle.com"
))

conn.commit()
conn.close()

print("Admin password updated successfully")