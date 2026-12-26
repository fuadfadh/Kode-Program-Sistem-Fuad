<!DOCTYPE html>
<html lang="en">

<head>

    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>Cyber Security Login</title>

    <link rel="stylesheet" href="style.css">

</head>

<body>

    <div class="container">

        <div class="login-box">

            <h1>Halaman Login</h1>

            <form method="POST" action="proses_login.php">

                <div class="input-group">

                    <label>Username</label>

                    <input 
                        type="text" 
                        name="username" 
                        placeholder="Masukkan Username"
                        required>

                </div>

                <div class="input-group">

                    <label>Password</label>

                    <input 
                        type="password" 
                        name="password" 
                        placeholder="Masukkan Password"
                        required>

                </div>

                <button class="btn" type="submit">

                    Login

                </button>

            </form>

        </div>

    </div>

</body>
</html>