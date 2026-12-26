"""Commits to try without having one at hand."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    message: str
    diff: str


EXAMPLES: dict[str, Example] = {
    "A crash": Example(
        "handle an empty cart on checkout",
        """diff --git a/shop/checkout.py b/shop/checkout.py
--- a/shop/checkout.py
+++ b/shop/checkout.py
@@ -18,5 +18,7 @@ def checkout(cart, customer):
-    total = sum(item.price for item in cart.items)
+    if cart is None or not cart.items:
+        return Receipt.empty(customer)
+    total = sum(item.price for item in cart.items)
     return charge(customer, total)
""",
    ),
    "Something new": Example(
        "add login with a one-time code",
        """diff --git a/auth/one_time_code.py b/auth/one_time_code.py
new file mode 100644
--- /dev/null
+++ b/auth/one_time_code.py
@@ -0,0 +1,8 @@
+import secrets
+
+
+def send_code(user, mailer):
+    code = f"{secrets.randbelow(10**6):06}"
+    user.remember_code(code)
+    mailer.send(user.email, code)
+    return code
""",
    ),
    "Only words": Example(
        "explain how to run the project",
        """diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -3,1 +3,6 @@
-See the wiki.
+## Run it
+
+Install the dependencies and start the server:
+
+    make install
+    make serve
""",
    ),
    "Upkeep": Example(
        "raise the minimum version of requests",
        """diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -8,3 +8,3 @@
 dependencies = [
-    "requests>=2.31",
+    "requests>=2.32",
 ]
""",
    ),
    "A hard one": Example(
        "use the new client everywhere",
        """diff --git a/api/orders.js b/api/orders.js
--- a/api/orders.js
+++ b/api/orders.js
@@ -1,6 +1,6 @@
-const request = require('./request')
+const client = require('./client')
 
 module.exports = function getOrders (id) {
-  return request('/orders/' + id, { retry: false })
+  return client.get('/orders/' + id)
 }
""",
    ),
}
