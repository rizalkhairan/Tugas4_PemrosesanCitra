import flet as ft


def main(page: ft.Page):
  left_panel = ft.Container(
      content=ft.Text("Left Panel (Sidebar)"),
      bgcolor=ft.Colors.BLUE_GREY_50,
      padding=20,
      expand=1,  # Takes 1/3 of the width
  )

  right_panel = ft.Container(
      content=ft.Text("Right Panel (Main Content)"),
      bgcolor=ft.Colors.WHITE,
      padding=20,
      expand=2,  # Takes 2/3 of the width
  )

  page.add(
      ft.Row(
          controls=[
              left_panel,
              ft.VerticalDivider(width=1),  # Optional separator line
              right_panel,
          ],
          expand=True,  # Makes the Row fill the screen height
          spacing=0,
      )
  )



if __name__ == "__main__":
    ft.run(main)
