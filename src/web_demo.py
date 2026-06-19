"""
Web-based interactive demonstration for orbital mechanics.
Uses Flask to provide a web interface for parameter adjustment and visualization.

This implements Rule 25: Real-time interactive demonstration (Web version).
"""

import numpy as np
import base64
from io import BytesIO
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from ephemeris import get_state
from conic import PatchedConic
from lunar_assist import LunarGravityAssist

try:
    from flask import Flask, render_template_string, jsonify, request
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Flask not available, web demo will use stub mode")


if FLASK_AVAILABLE:
    app = Flask(__name__)

    # Initialize lunar assist
    lunar_assist = LunarGravityAssist()

    HTML_TEMPLATE = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Orbital Mechanics Interactive Demo</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .container {
                display: flex;
                gap: 20px;
            }
            .controls {
                flex: 0 0 300px;
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            .plot-area {
                flex: 1;
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1, h2 {
                color: #333;
            }
            .control-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
            }
            input[type="range"] {
                width: 100%;
            }
            select {
                width: 100%;
                padding: 8px;
            }
            .value-display {
                color: #0066cc;
                font-weight: bold;
            }
            .results {
                background: #f9f9f9;
                padding: 10px;
                border-radius: 5px;
                margin-top: 20px;
                font-family: monospace;
                font-size: 14px;
            }
            .legend {
                margin-top: 20px;
                padding: 10px;
                background: #e6f3ff;
                border-radius: 5px;
                font-size: 12px;
            }
            button {
                background: #0066cc;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
                width: 100%;
                margin-top: 10px;
            }
            button:hover {
                background: #0052a3;
            }
            img {
                max-width: 100%;
                height: auto;
            }
        </style>
    </head>
    <body>
        <h1>Orbital Mechanics Interactive Demo</h1>
        <p>Adjust mission parameters to visualize the resulting trajectory.</p>

        <div class="container">
            <div class="controls">
                <h2>Mission Parameters</h2>

                <div class="control-group">
                    <label for="dayOfYear">Launch Date (Day of Year 2026):</label>
                    <input type="range" id="dayOfYear" min="1" max="365" value="168" oninput="updateValue('dayValue', this.value)">
                    <span class="value-display" id="dayValue">168</span>
                </div>

                <div class="control-group">
                    <label for="perilune">Perilune Distance (km):</label>
                    <input type="range" id="perilune" min="2000" max="50000" value="10000" oninput="updateValue('periluneValue', this.value)">
                    <span class="value-display" id="periluneValue">10000 km</span>
                </div>

                <div class="control-group">
                    <label for="perihelion">Perihelion Distance (AU):</label>
                    <input type="range" id="perihelion" min="0.1" max="0.4" step="0.01" value="0.3" oninput="updateValue('perihelionValue', this.value + ' AU')">
                    <span class="value-display" id="perihelionValue">0.30 AU</span>
                </div>

                <div class="control-group">
                    <label for="flybySide">Flyby Side:</label>
                    <select id="flybySide">
                        <option value="leading">Leading (Energy Gain)</option>
                        <option value="trailing">Trailing (Energy Loss)</option>
                    </select>
                </div>

                <button onclick="calculateMission()">Calculate Mission</button>

                <div class="results" id="results">
                    <p>Adjust parameters and click "Calculate Mission" to see results.</p>
                </div>

                <div class="legend">
                    <strong>Legend:</strong><br>
                    🟡 Sun<br>
                    🔵 Earth Orbit<br>
                    ⚪ Moon Orbit<br>
                    🔴 Rocket Trajectory<br>
                    ⭐ Perihelion
                </div>
            </div>

            <div class="plot-area">
                <h2>Trajectory Visualization</h2>
                <img id="plotImage" src="" alt="Trajectory plot" style="display: none;">
                <p id="loading" style="display: none;">Calculating...</p>
            </div>
        </div>

        <script>
            function updateValue(id, value) {
                document.getElementById(id).textContent = value;
            }

            function calculateMission() {
                document.getElementById('loading').style.display = 'block';
                document.getElementById('plotImage').style.display = 'none';

                const params = {
                    day_of_year: parseInt(document.getElementById('dayOfYear').value),
                    r_m: parseFloat(document.getElementById('perilune').value),
                    r_p_au: parseFloat(document.getElementById('perihelion').value),
                    side: document.getElementById('flybySide').value
                };

                fetch('/calculate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(params)
                })
                .then(response => response.json())
                .then(data => {
                    document.getElementById('plotImage').src = 'data:image/png;base64,' + data.plot;
                    document.getElementById('plotImage').style.display = 'block';
                    document.getElementById('loading').style.display = 'none';

                    document.getElementById('results').innerHTML = data.results;
                })
                .catch(error => {
                    document.getElementById('loading').style.display = 'none';
                    document.getElementById('results').innerHTML = 'Error: ' + error.message;
                });
            }
        </script>
    </body>
    </html>
    """


    @app.route('/')
    def index():
        """Render the main page."""
        return render_template_string(HTML_TEMPLATE)


    @app.route('/calculate', methods=['POST'])
    def calculate():
        """Calculate mission trajectory."""
        params = request.json

        day_of_year = params['day_of_year']
        r_m = params['r_m']
        r_p_au = params['r_p_au']
        side = params['side']

        # Convert day of year to date
        from datetime import datetime, timedelta
        ref_date = datetime(2026, 1, 1)
        launch_date = ref_date + timedelta(days=day_of_year - 1)

        try:
            # Create plot
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 8))

            # Get parameters
            r_p = r_p_au * AU

            # Plot Sun
            ax.plot(0, 0, 'o', color=COLORS['sun'], markersize=15, label='Sun')

            # Plot Earth orbit
            theta = np.linspace(0, 2*np.pi, 100)
            earth_orbit_x = R1 * np.cos(theta)
            earth_orbit_y = R1 * np.sin(theta)
            ax.plot(earth_orbit_x, earth_orbit_y, '--', color=COLORS['earth'],
                   alpha=0.3, label='Earth Orbit')

            # Get Earth position at launch
            earth_pos, earth_vel = get_state('earth', launch_date.strftime('%Y-%m-%d'), '@10')
            ax.plot(earth_pos[0], earth_pos[1], 'o', color=COLORS['earth'],
                   markersize=8, label='Earth at Launch')

            # Get Moon position at launch
            moon_pos, moon_vel = get_state('moon', launch_date.strftime('%Y-%m-%d'), '@10')
            ax.plot(moon_pos[0], moon_pos[1], 'o', color=COLORS['moon'],
                   markersize=5, label='Moon at Launch')

            # Calculate transfer orbit
            conic = PatchedConic(r_p, R1, KS)
            elements = conic.compute_orbit_elements()

            # Plot transfer ellipse
            theta = np.linspace(np.pi, 3*np.pi, 100)
            a = elements['a']
            e = elements['e']
            p = a * (1 - e**2)
            r = p / (1 + e * np.cos(theta - np.pi))

            # Convert to heliocentric coordinates
            earth_angle = np.arctan2(earth_pos[1], earth_pos[0])

            x_ell = r * np.cos(theta)
            y_ell = r * np.sin(theta)

            # Rotate to match Earth's position at launch
            x_rot = x_ell * np.cos(earth_angle) - y_ell * np.sin(earth_angle)
            y_rot = x_ell * np.sin(earth_angle) + y_ell * np.cos(earth_angle)

            ax.plot(x_rot, y_rot, '-', color=COLORS['rocket'],
                   linewidth=2, label='Transfer Trajectory')

            # Mark perihelion
            peri_idx = np.argmin(r)
            ax.plot(x_rot[peri_idx], y_rot[peri_idx], '*',
                   color='orange', markersize=12, label='Perihelion')

            # Set plot limits
            limit = 1.5 * AU
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect('equal')
            ax.set_xlabel('x (km)')
            ax.set_ylabel('y (km)')
            ax.set_title(f'Trajectory for {launch_date.strftime("%Y-%m-%d")}')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right')

            # Convert plot to base64
            buffer = BytesIO()
            fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plot_base64 = base64.b64encode(buffer.read()).decode()
            plt.close(fig)

            # Calculate mission parameters
            flight_time = conic.flight_time(theta_start=np.pi)[0]
            delta_v = abs(conic.heliocentric_velocity()['delta_v'])

            # Add lunar assist info
            flyby = lunar_assist.analytical_flyby(launch_date.strftime('%Y-%m-%d'), r_m, side)

            # Build results string
            results = f"""<strong>Mission Results:</strong><br>
Launch Date: {launch_date.strftime("%Y-%m-%d")}<br>
Perilune Distance: {r_m:.0f} km<br>
Perihelion Distance: {r_p_au:.3f} AU<br>
Flyby Side: {side}<br><br>
<strong>Orbital Parameters:</strong><br>
Transfer Time: {flight_time/DAY_SEC:.1f} days<br>
Heliocentric Δv: {delta_v:.2f} km/s<br>
Earth-Sun Distance: {np.linalg.norm(earth_pos)/AU:.3f} AU<br><br>
<strong>Lunar Flyby:</strong><br>
Deflection: {flyby['deflection_angle_deg']:.2f}°<br>
Velocity Gain: {flyby['delta_v_gain']:.4f} km/s<br>
V_in: {flyby['v_in_mag']:.4f} km/s<br>
V_out: {flyby['v_out_mag']:.4f} km/s
"""

            return jsonify({
                'plot': plot_base64,
                'results': results
            })

        except Exception as e:
            return jsonify({
                'error': str(e)
            }), 500


    def run_server(host='0.0.0.0', port=5000, debug=False):
        """Run the Flask server."""
        app.run(host=host, port=port, debug=debug)


else:
    # Stub mode for when Flask is not available
    def run_server(host='0.0.0.0', port=5000, debug=False):
        """Stub function when Flask is not available."""
        print("Flask is not available. Please install it with: pip install flask")
        print("Web demo requires Flask to run.")
        return None


def main():
    """Run the web demo."""
    run_server(debug=False)


if __name__ == '__main__':
    main()