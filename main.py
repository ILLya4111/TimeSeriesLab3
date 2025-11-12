"""
Лабораторна робота №3: Статистичне навчання за динамічним Time Series
Автор: Ващишин Ілля Леонідович
Група: ІО-25
Викладач: Писарчук Олексій

Реалізація:
- Група вимог 1: Парсинг/синтез даних, виявлення аномалій, фільтри Калмана
- Група вимог 2: Адаптивна модифікація фільтрів
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10


class KalmanFilterAnalyzer:
    """Клас для аналізу часових рядів з використанням фільтрів Калмана"""

    def __init__(self):
        self.data = None
        self.cleaned_data = None
        self.data_source = None
        self.column_name = None

    #Оотримання даних

    def get_data_source(self):
        """Вибір джерела даних"""
        print("\nВИБІР ДЖЕРЕЛА ДАНИХ")
        print("1 - Парсинг реальних даних з API НБУ")
        print("2 - Синтез штучних даних")

        while True:
            choice = input("\nВаш вибір (1 або 2): ").strip()
            if choice in ['1', '2']:
                return choice
            print("Помилка! Введіть 1 або 2")

    def parse_currency_data(self):
        """Парсинг реальних даних про валютні курси з API НБУ"""
        print("\nПАРСИНГ ДАНИХ З API НБУ")

        currencies = {
            '1': ('USD', 840),
            '2': ('EUR', 978),
            '3': ('PLN', 985)
        }

        print("\nОберіть валюту:")
        print("1 - USD (долар США)")
        print("2 - EUR (євро)")
        print("3 - PLN (польський злотий)")

        while True:
            choice = input("\nВаш вибір (1-3): ").strip()
            if choice in currencies:
                currency_name, currency_code = currencies[choice]
                break
            print("Помилка! Введіть число від 1 до 3")

        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=365)

        print(f"\nЗавантаження даних {currency_name}...")
        print(f"Період: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}")

        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        rates = []
        valid_dates = []

        for i, date in enumerate(dates):
            if i % 50 == 0:
                print(f"Прогрес: {i}/{len(dates)} днів")

            date_str = date.strftime('%Y%m%d')
            url = f'https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={currency_name}&date={date_str}&json'

            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data and len(data) > 0:
                        rates.append(data[0]['rate'])
                        valid_dates.append(date)
            except:
                continue

            if i % 10 == 0:
                import time
                time.sleep(0.1)

        if len(rates) == 0:
            print("\nПомилка: не вдалося отримати дані!")
            return None

        df = pd.DataFrame({
            'date': valid_dates,
            'value': rates
        })

        self.data = df['value'].values
        self.data_source = f'parsed_{currency_name}'
        self.column_name = currency_name

        filename = f'lab3_parsed_{currency_name}_data.csv'
        df.to_csv(filename, index=False, encoding='utf-8')

        print(f"\nПарсинг завершено успішно!")
        print(f"Отримано {len(rates)} записів")
        print(f"Збережено у файл: {filename}")

        return self.data

    def synthesize_data(self):
        """Синтез штучних даних"""
        print("\nСИНТЕЗ ШТУЧНИХ ДАНИХ")

        print("\nОберіть тип тренду:")
        print("1 - Квадратичний")
        print("2 - Лінійний")
        print("3 - Кубічний")

        while True:
            trend_choice = input("\nТип тренду (1-3): ").strip()
            if trend_choice in ['1', '2', '3']:
                break
            print("Помилка! Введіть 1, 2 або 3")

        print("\nОберіть тип похибки:")
        print("1 - Нормальна")
        print("2 - Експоненційна")

        while True:
            noise_choice = input("\nТип похибки (1 або 2): ").strip()
            if noise_choice in ['1', '2']:
                break
            print("Помилка! Введіть 1 або 2")

        n = 500
        x = np.linspace(0, 10, n)

        if trend_choice == '1':
            trend = 1.5 * x**2 + 2 * x + 40
            trend_name = "квадратичний"
        elif trend_choice == '2':
            trend = 4 * x + 35
            trend_name = "лінійний"
        else:
            trend = 0.3 * x**3 + 0.5 * x**2 + 2 * x + 30
            trend_name = "кубічний"

        if noise_choice == '1':
            noise = np.random.normal(0, 2, n)
            noise_name = "нормальна"
        else:
            noise = np.random.exponential(1.5, n) - 1.5
            noise_name = "експоненційна"

        synthetic_data = trend + noise

        self.data = synthetic_data
        self.data_source = f'synthetic_{trend_name}_{noise_name}'
        self.column_name = f'{trend_name}+{noise_name}'

        print(f"\nСинтез завершено успішно!")
        print(f"Тренд: {trend_name}")
        print(f"Похибка: {noise_name}")
        print(f"Розмір вибірки: {n}")

        return self.data

    def add_anomalies(self, data, anomaly_rate=0.05):
        """Додавання аномалій до даних"""
        n = len(data)
        n_anomalies = int(n * anomaly_rate)

        anomaly_data = data.copy()
        anomaly_indices = np.random.choice(n, n_anomalies, replace=False)

        data_std = np.std(data)
        data_mean = np.mean(data)

        for idx in anomaly_indices:
            if np.random.rand() > 0.5:
                anomaly_data[idx] = data_mean + np.random.uniform(4, 6) * data_std
            else:
                anomaly_data[idx] = data_mean - np.random.uniform(4, 6) * data_std

        print(f"\nДодано {n_anomalies} аномалій ({anomaly_rate*100:.1f}%)")
        return anomaly_data, anomaly_indices

    #Виявлення та очищення аномалій

    def detect_anomalies_zscore(self, data, threshold=3):
        """Виявлення аномалій методом Z-score"""
        mean = np.mean(data)
        std = np.std(data)
        z_scores = np.abs((data - mean) / std)
        return z_scores > threshold

    def detect_anomalies_iqr(self, data):
        """Виявлення аномалій методом IQR"""
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        return (data < lower_bound) | (data > upper_bound)

    def clean_anomalies(self, data):
        """Очищення даних від аномалій"""
        print("\nОЧИЩЕННЯ ВІД АНОМАЛІЙ")

        anomalies_zscore = self.detect_anomalies_zscore(data)
        anomalies_iqr = self.detect_anomalies_iqr(data)
        anomalies = anomalies_zscore | anomalies_iqr

        n_anomalies = np.sum(anomalies)

        print(f"\nВиявлено аномалій:")
        print(f"  Z-score метод: {np.sum(anomalies_zscore)}")
        print(f"  IQR метод: {np.sum(anomalies_iqr)}")
        print(f"  Всього (об'єднано): {n_anomalies} ({n_anomalies/len(data)*100:.2f}%)")

        cleaned_data = data.copy()
        median_value = np.median(data[~anomalies])
        cleaned_data[anomalies] = median_value

        print(f"\nАномалії замінено медіаною: {median_value:.4f}")

        return cleaned_data, anomalies

    #Фільтри Калмана

    def alpha_beta_filter(self, data, alpha=0.5, beta=0.5):
        """
        Alfa-Beta фільтр (фільтр Калмана 1-го порядку)
        Призначений для згладжування даних з постійною швидкістю зміни
        """
        n = len(data)
        filtered = np.zeros(n)
        velocity = np.zeros(n)

        # Ініціалізація
        filtered[0] = data[0]
        velocity[0] = 0

        dt = 1.0  # Крок часу

        for i in range(1, n):
            # Прогноз
            predicted = filtered[i-1] + velocity[i-1] * dt

            # Оновлення
            residual = data[i] - predicted
            filtered[i] = predicted + alpha * residual
            velocity[i] = velocity[i-1] + (beta / dt) * residual

        return filtered, velocity

    def alpha_beta_gamma_filter(self, data, alpha=0.5, beta=0.4, gamma=0.1):
        """
        Alfa-Beta-Gamma фільтр (фільтр Калмана 2-го порядку)
        Призначений для згладжування даних з прискоренням
        """
        n = len(data)
        filtered = np.zeros(n)
        velocity = np.zeros(n)
        acceleration = np.zeros(n)

        # Ініціалізація
        filtered[0] = data[0]
        velocity[0] = 0
        acceleration[0] = 0

        dt = 1.0

        for i in range(1, n):
            # Прогноз
            predicted = filtered[i-1] + velocity[i-1] * dt + 0.5 * acceleration[i-1] * dt**2
            predicted_velocity = velocity[i-1] + acceleration[i-1] * dt

            # Оновлення
            residual = data[i] - predicted
            filtered[i] = predicted + alpha * residual
            velocity[i] = predicted_velocity + (beta / dt) * residual
            acceleration[i] = acceleration[i-1] + (2 * gamma / dt**2) * residual

        return filtered, velocity, acceleration

    def adaptive_alpha_beta_gamma_filter(self, data):
        """
        Адаптивний Alfa-Beta-Gamma фільтр
        Автоматично адаптує параметри для уникнення розходження
        """
        n = len(data)
        filtered = np.zeros(n)
        velocity = np.zeros(n)
        acceleration = np.zeros(n)

        # Початкові параметри
        alpha = 0.5
        beta = 0.4
        gamma = 0.1

        # Ініціалізація
        filtered[0] = data[0]
        velocity[0] = 0
        acceleration[0] = 0

        dt = 1.0
        window_size = 10
        residuals_history = []

        alpha_history = [alpha]
        beta_history = [beta]
        gamma_history = [gamma]

        for i in range(1, n):
            # Прогноз
            predicted = filtered[i-1] + velocity[i-1] * dt + 0.5 * acceleration[i-1] * dt**2
            predicted_velocity = velocity[i-1] + acceleration[i-1] * dt

            # Обчислення залишку
            residual = data[i] - predicted
            residuals_history.append(abs(residual))

            # Адаптація параметрів
            if len(residuals_history) >= window_size:
                recent_residuals = residuals_history[-window_size:]
                residual_std = np.std(recent_residuals)
                residual_mean = np.mean(recent_residuals)

                # Якщо залишки великі - збільшуємо alpha (більше довіри вимірам)
                # Якщо малі - зменшуємо alpha (більше довіри моделі)
                if residual_std > 0:
                    adaptation_factor = min(abs(residual) / (residual_std + 1e-6), 2.0)

                    # Адаптація alpha
                    if adaptation_factor > 1.5:
                        alpha = min(alpha * 1.1, 0.9)
                        beta = min(beta * 1.05, 0.8)
                        gamma = min(gamma * 1.05, 0.5)
                    elif adaptation_factor < 0.5:
                        alpha = max(alpha * 0.9, 0.1)
                        beta = max(beta * 0.95, 0.05)
                        gamma = max(gamma * 0.95, 0.01)

            alpha_history.append(alpha)
            beta_history.append(beta)
            gamma_history.append(gamma)

            # Оновлення
            filtered[i] = predicted + alpha * residual
            velocity[i] = predicted_velocity + (beta / dt) * residual
            acceleration[i] = acceleration[i-1] + (2 * gamma / dt**2) * residual

        return filtered, velocity, acceleration, alpha_history, beta_history, gamma_history

    def calculate_filter_metrics(self, original, filtered):
        """Розрахунок метрик якості фільтрації"""
        mse = np.mean((original - filtered)**2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(original - filtered))

        # Коефіцієнт детермінації
        ss_res = np.sum((original - filtered)**2)
        ss_tot = np.sum((original - np.mean(original))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }

    #Візуалізація

    def visualize_results(self, original_data, cleaned_data, anomalies,
                         ab_filtered, abg_filtered, adaptive_filtered,
                         ab_metrics, abg_metrics, adaptive_metrics,
                         alpha_hist=None, beta_hist=None, gamma_hist=None):
        """Комплексна візуалізація результатів"""

        fig = plt.figure(figsize=(20, 14))
        x = np.arange(len(original_data))

        # 1. Оригінальні дані з аномаліями
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(x, original_data, 'b-', alpha=0.6, linewidth=1, label='Дані')
        if np.any(anomalies):
            ax1.scatter(x[anomalies], original_data[anomalies],
                       c='red', s=50, marker='x', linewidths=2, label='Аномалії')
        ax1.set_title('Оригінальні дані з аномаліями', fontweight='bold')
        ax1.set_xlabel('Індекс')
        ax1.set_ylabel('Значення')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Очищені дані
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(x, original_data, 'r-', alpha=0.5, linewidth=1, label='До очищення')
        ax2.plot(x, cleaned_data, 'g-', alpha=0.7, linewidth=1.5, label='Після очищення')
        ax2.set_title('Порівняння: до/після очищення', fontweight='bold')
        ax2.set_xlabel('Індекс')
        ax2.set_ylabel('Значення')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Alpha-Beta фільтр
        ax3 = plt.subplot(3, 3, 3)
        ax3.plot(x, cleaned_data, 'b.', alpha=0.4, markersize=3, label='Дані')
        ax3.plot(x, ab_filtered, 'r-', linewidth=2, label='Alpha-Beta фільтр')
        ax3.set_title(f'Alpha-Beta фільтр\nR²={ab_metrics["R2"]:.4f}, RMSE={ab_metrics["RMSE"]:.4f}',
                     fontweight='bold')
        ax3.set_xlabel('Індекс')
        ax3.set_ylabel('Значення')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Alpha-Beta-Gamma фільтр
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(x, cleaned_data, 'b.', alpha=0.4, markersize=3, label='Дані')
        ax4.plot(x, abg_filtered, 'g-', linewidth=2, label='Alpha-Beta-Gamma фільтр')
        ax4.set_title(f'Alpha-Beta-Gamma фільтр\nR²={abg_metrics["R2"]:.4f}, RMSE={abg_metrics["RMSE"]:.4f}',
                     fontweight='bold')
        ax4.set_xlabel('Індекс')
        ax4.set_ylabel('Значення')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Адаптивний фільтр
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(x, cleaned_data, 'b.', alpha=0.4, markersize=3, label='Дані')
        ax5.plot(x, adaptive_filtered, 'm-', linewidth=2, label='Адаптивний фільтр')
        ax5.set_title(f'Адаптивний Alpha-Beta-Gamma\nR²={adaptive_metrics["R2"]:.4f}, RMSE={adaptive_metrics["RMSE"]:.4f}',
                     fontweight='bold')
        ax5.set_xlabel('Індекс')
        ax5.set_ylabel('Значення')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Порівняння всіх фільтрів
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(x, cleaned_data, 'k.', alpha=0.3, markersize=2, label='Дані')
        ax6.plot(x, ab_filtered, 'r-', linewidth=1.5, alpha=0.7, label='Alpha-Beta')
        ax6.plot(x, abg_filtered, 'g-', linewidth=1.5, alpha=0.7, label='Alpha-Beta-Gamma')
        ax6.plot(x, adaptive_filtered, 'm-', linewidth=1.5, alpha=0.7, label='Адаптивний')
        ax6.set_title('Порівняння всіх фільтрів', fontweight='bold')
        ax6.set_xlabel('Індекс')
        ax6.set_ylabel('Значення')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # 7. Залишки фільтрів
        ax7 = plt.subplot(3, 3, 7)
        ab_residuals = cleaned_data - ab_filtered
        abg_residuals = cleaned_data - abg_filtered
        adaptive_residuals = cleaned_data - adaptive_filtered

        ax7.plot(x, ab_residuals, 'r-', alpha=0.6, linewidth=1, label='Alpha-Beta')
        ax7.plot(x, abg_residuals, 'g-', alpha=0.6, linewidth=1, label='Alpha-Beta-Gamma')
        ax7.plot(x, adaptive_residuals, 'm-', alpha=0.6, linewidth=1, label='Адаптивний')
        ax7.axhline(y=0, color='k', linestyle='--', linewidth=2)
        ax7.set_title('Залишки фільтрів', fontweight='bold')
        ax7.set_xlabel('Індекс')
        ax7.set_ylabel('Залишок')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

        # 8. Адаптація параметрів
        if alpha_hist is not None:
            ax8 = plt.subplot(3, 3, 8)
            ax8.plot(alpha_hist, 'r-', linewidth=2, label='Alpha')
            ax8.plot(beta_hist, 'g-', linewidth=2, label='Beta')
            ax8.plot(gamma_hist, 'b-', linewidth=2, label='Gamma')
            ax8.set_title('Адаптація параметрів фільтра', fontweight='bold')
            ax8.set_xlabel('Індекс')
            ax8.set_ylabel('Значення параметра')
            ax8.legend()
            ax8.grid(True, alpha=0.3)

        # 9. Метрики якості
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')

        metrics_text = f"""
ПОРІВНЯННЯ МЕТРИК ЯКОСТІ

Alpha-Beta фільтр:
  R² = {ab_metrics['R2']:.6f}
  RMSE = {ab_metrics['RMSE']:.4f}
  MAE = {ab_metrics['MAE']:.4f}

Alpha-Beta-Gamma фільтр:
  R² = {abg_metrics['R2']:.6f}
  RMSE = {abg_metrics['RMSE']:.4f}
  MAE = {abg_metrics['MAE']:.4f}

Адаптивний фільтр:
  R² = {adaptive_metrics['R2']:.6f}
  RMSE = {adaptive_metrics['RMSE']:.4f}
  MAE = {adaptive_metrics['MAE']:.4f}

Розмір вибірки: {len(cleaned_data)}
Виявлено аномалій: {np.sum(anomalies)}
"""

        ax9.text(0.1, 0.5, metrics_text, fontsize=11,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        filename = f'lab3_results_{self.data_source}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\nГрафіки збережено: {filename}")
        plt.close()

    #Головний процес

    def run_analysis(self):
        """Головний процес аналізу"""
        print("ЛАБОРАТОРНА РОБОТА №3")
        print("Статистичне навчання за динамічним Time Series")
        print("Фільтри Калмана та адаптивна модифікація")

        # 1. Вибір джерела даних
        source = self.get_data_source()

        if source == '1':
            data = self.parse_currency_data()
        else:
            data = self.synthesize_data()

        if data is None:
            print("\nПомилка: не вдалося отримати дані!")
            return

        # 2. Додавання аномалій (тільки для синтезованих даних)
        if source == '2':
            print("\nДОДАВАННЯ АНОМАЛІЙ")
            data, true_anomaly_indices = self.add_anomalies(data, anomaly_rate=0.05)

        # 3. Очищення від аномалій
        cleaned_data, anomalies = self.clean_anomalies(data)

        # 4. Застосування фільтрів

        #Alpha-Beta фільтр
        ab_filtered, ab_velocity = self.alpha_beta_filter(cleaned_data)
        ab_metrics = self.calculate_filter_metrics(cleaned_data, ab_filtered)

        #Alpha-Beta-Gamma фільтр
        abg_filtered, abg_velocity, abg_acceleration = self.alpha_beta_gamma_filter(cleaned_data)
        abg_metrics = self.calculate_filter_metrics(cleaned_data, abg_filtered)

        #Адаптивний Alpha-Beta-Gamma фільтр
        adaptive_filtered, adaptive_velocity, adaptive_acceleration, \
            alpha_hist, beta_hist, gamma_hist = self.adaptive_alpha_beta_gamma_filter(cleaned_data)
        adaptive_metrics = self.calculate_filter_metrics(cleaned_data, adaptive_filtered)

        # 5. Виведення результатів
        print("\nРЕЗУЛЬТАТИ ФІЛЬТРАЦІЇ")

        print("\nAlpha-Beta фільтр:")
        print(f"  R² = {ab_metrics['R2']:.6f}")
        print(f"  RMSE = {ab_metrics['RMSE']:.4f}")
        print(f"  MAE = {ab_metrics['MAE']:.4f}")

        print("\nAlpha-Beta-Gamma фільтр:")
        print(f"  R² = {abg_metrics['R2']:.6f}")
        print(f"  RMSE = {abg_metrics['RMSE']:.4f}")
        print(f"  MAE = {abg_metrics['MAE']:.4f}")

        print("\nАдаптивний фільтр:")
        print(f"  R² = {adaptive_metrics['R2']:.6f}")
        print(f"  RMSE = {adaptive_metrics['RMSE']:.4f}")
        print(f"  MAE = {adaptive_metrics['MAE']:.4f}")

        # Визначення найкращого фільтра
        best_filter = max(
            [('Alpha-Beta', ab_metrics['R2']),
             ('Alpha-Beta-Gamma', abg_metrics['R2']),
             ('Адаптивний', adaptive_metrics['R2'])],
            key=lambda x: x[1]
        )

        print(f"\nНАЙКРАЩИЙ ФІЛЬТР: {best_filter[0]} (R² = {best_filter[1]:.6f})")

        # 6. Візуалізація
        print("\nВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ")

        self.visualize_results(
            data, cleaned_data, anomalies,
            ab_filtered, abg_filtered, adaptive_filtered,
            ab_metrics, abg_metrics, adaptive_metrics,
            alpha_hist, beta_hist, gamma_hist
        )

        print("\nАНАЛІЗ ЗАВЕРШЕНО УСПІШНО!")
        print(f"\nЗгенерований файл: lab3_results_{self.data_source}.png (графіки)")


def main():
    """Головна функція"""
    analyzer = KalmanFilterAnalyzer()
    analyzer.run_analysis()


if __name__ == "__main__":
    main()