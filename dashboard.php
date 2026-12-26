<?php
session_start();

if(!isset($_SESSION['username'])){
    header("Location: login.php");
}
?>

<!DOCTYPE html>
<html>
<head>
    <title>Dashboard Cyber Security</title>
    <link rel="stylesheet" href="style.css?v=1.1">
</head>
<body>

<div class="dashboard">

    <!-- NAVBAR -->

    <div class="navbar">

        <h2>
            Cyber Security Dashboard
        </h2>

        <a class="logout" href="logout.php">
            Logout
        </a>

    </div>

    <!-- HERO SECTION -->

    <div class="hero">

        <div class="hero-text">

            <h1>
                Pentingnya Keamanan Jaringan
            </h1>

            <p>
                Keamanan jaringan merupakan aspek penting dalam melindungi sistem informasi dari ancaman siber seperti malware, brute force attack, SQL Injection, phishing, ransomware, dan Distributed Denial of Service (DDoS).
            </p>

            <p>
                Pada lingkungan kampus, keamanan jaringan diperlukan untuk menjaga kerahasiaan data akademik, data mahasiswa, dan layanan digital agar tetap aman serta tersedia secara optimal.
            </p>

            <p>
                Integrasi firewall, Intrusion Detection System (IDS), dan machine learning dapat meningkatkan kemampuan deteksi ancaman secara real-time.
            </p>

        </div>

        <div class="hero-image">

            <img 
                src="img/cybersecurity.jpg" alt="">

        </div>

    </div>

    <!-- CARD SECTION -->

    <div class="card-container">

        <div class="card">

            <img 
                src="img/firewall.png" 
                alt="Firewall">

            <h3>Firewall Protection</h3>

            <p>
                Firewall berfungsi menyaring lalu lintas jaringan dan memblokir akses mencurigakan berdasarkan aturan keamanan.
            </p>

        </div>

        <div class="card">

            <img 
                src="img/IDS.png" 
                alt="IDS">

            <h3>Intrusion Detection System</h3>

            <p>
                IDS digunakan untuk mendeteksi aktivitas abnormal dan memberikan notifikasi terhadap kemungkinan serangan siber.
            </p>

        </div>

        <div class="card">

            <img 
                src="img/machine learnig.png" 
                alt="Machine Learning">

            <h3>Machine Learning Security</h3>

            <p>
                Algoritma machine learning seperti Random Forest mampu mengenali pola serangan dan membantu analisis keamanan jaringan.
            </p>

        </div>

    </div>

    <!-- INFO SECTION -->

    <div class="info-section">

        <h2>
            Ancaman Siber yang Umum Terjadi
        </h2>

        <div class="threat-grid">

            <div class="threat-box">
                <h3>SQL Injection</h3>
                <p>
                    Teknik serangan yang memanfaatkan celah query database untuk mengambil atau memanipulasi data.
                </p>
            </div>

            <div class="threat-box">
                <h3>Brute Force Attack</h3>
                <p>
                    Percobaan login berulang menggunakan kombinasi password hingga menemukan kredensial yang benar.
                </p>
            </div>

            <div class="threat-box">
                <h3>DDoS Attack</h3>
                <p>
                    Serangan yang membanjiri server dengan trafik berlebihan hingga layanan tidak dapat diakses.
                </p>
            </div>

        </div>

    </div>

</div>

</body>
</html>