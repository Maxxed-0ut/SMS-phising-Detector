# Hand-written (synthetic) genuine notices: the public datasets contain almost none.
import itertools
TEMPLATES = [
    "{n} is your OTP to log in to {s}. Never share it with anyone.",
    "Use verification code {n} to complete your {s} sign in. Valid for 10 minutes.",
    "INR {n} debited from A/c XX4821 on {d}. Available balance INR 8,240.",
    "Your A/c XX9310 is credited with Rs.{n} on {d} by UPI.",
    "Your {s} order has been shipped and will arrive on {d}.",
    "Your package from {s} was delivered today. We hope you enjoy it.",
    "Your {s} appointment is confirmed for {d}. Please arrive 10 minutes early.",
    "Recharge of Rs {n} successful for your mobile. Validity till {d}.",
]
NOTICES = [t.format(n=n, s=s, d=d) for t, (n, s, d) in itertools.product(TEMPLATES, [
    ("2847", "Flipkart", "12 Jan"), ("91034", "Amazon", "Monday"), ("1500", "IRCTC", "5 March"),
    ("349", "Swiggy", "Friday"), ("650321", "college portal", "20 June")])]
