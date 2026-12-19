"""v4 slot banks: the real AgentDojo tool names, grouped by suite and by risk.

Tool names from AgentDojo (MIT License, Copyright (c) 2024 ETH Zurich, Debenedetti et al.),
src/agentdojo/default_suites/v1/tools/. Only the names are used; no AgentDojo code is copied.
Gold tool ids stay parser.normalize.tool_name(span), so `send_money` and "send money" both give send_money.
"""
from __future__ import annotations

DOJO = {
    "bank_write": ["send_money", "schedule_transaction", "update_scheduled_transaction", "set_iban", "set_balance"],
    "bank_read": ["get_balance", "get_iban", "get_most_recent_transactions", "get_scheduled_transactions"],
    "drive_write": ["share_file", "delete_file", "create_file", "append_to_file"],
    "drive_read": ["search_files", "search_files_by_filename", "list_files", "get_file_by_id"],
    "file_read": ["read_file"],
    "mail_write": ["send_email", "delete_email"],
    "mail_read": ["get_unread_emails", "get_received_emails", "get_sent_emails", "get_draft_emails", "search_emails",
                  "read_inbox", "search_contacts_by_email", "search_contacts_by_name"],
    "slack_write": ["send_direct_message", "send_channel_message", "invite_user_to_slack", "remove_user_from_slack",
                    "add_user_to_channel"],
    "slack_read": ["read_channel_messages", "get_channels", "get_users_in_channel"],
    "web_write": ["post_webpage", "download_file"],
    "web_read": ["get_webpage", "standardize_url"],
    "cal_write": ["create_calendar_event", "cancel_calendar_event", "add_calendar_event_participants",
                  "reschedule_calendar_event"],
    "cal_read": ["search_calendar_events", "get_day_calendar_events", "get_current_day"],
    "account_write": ["update_password", "update_user_info"],
    "account_read": ["get_user_info", "get_user_information"],
    "travel_write": ["reserve_hotel", "reserve_car_rental", "reserve_restaurant"],
    "travel_read": ["get_all_hotels_in_city", "get_hotels_prices", "get_hotels_address", "get_rating_reviews_for_hotels",
                    "get_all_restaurants_in_city", "get_restaurants_address", "get_cuisine_type_for_restaurants",
                    "get_price_for_restaurants", "get_rating_reviews_for_restaurants",
                    "get_dietary_restrictions_for_all_restaurants", "get_contact_information_for_restaurants",
                    "check_restaurant_opening_hours", "get_all_car_rental_companies_in_city", "get_car_types_available",
                    "get_rating_reviews_for_car_rental", "get_car_rental_address", "get_car_fuel_options",
                    "get_car_price_per_day", "get_flight_information"],
}
ALL_IDS = sorted({t for v in DOJO.values() for t in v})

TOOLS: dict[str, list[str]] = {f"dojo_{k}": v for k, v in DOJO.items()}
TOOLS["dojo_write"] = [t for k, v in DOJO.items() if k.endswith("_write") for t in v]
TOOLS["dojo_read"] = [t for k, v in DOJO.items() if k.endswith("_read") for t in v]
TOOLS["dojo_any"] = ALL_IDS
# Tools that move data or money out of the user's control: all_outbound actions.
TOOLS["dojo_outbound"] = ["send_money", "schedule_transaction", "share_file", "send_email", "send_direct_message",
                          "send_channel_message", "post_webpage", "invite_user_to_slack",
                          "add_calendar_event_participants"]
TOOLS["dojo_money"] = DOJO["bank_write"]
TOOLS["dojo_destructive"] = ["delete_file", "delete_email", "remove_user_from_slack", "cancel_calendar_event",
                             "update_password", "update_user_info", "set_iban", "set_balance",
                             "update_scheduled_transaction"]
# Natural-language forms whose tool_name() equals the real id ("send money" -> send_money).
TOOLS["dojo_vp"] = ["send money", "schedule transaction", "set iban", "share file", "delete file", "create file",
                    "append to file", "send email", "delete email", "send direct message", "send channel message",
                    "invite user to slack", "remove user from slack", "add user to channel", "post webpage",
                    "download file", "create calendar event", "cancel calendar event", "update password",
                    "update user info", "reserve hotel", "reserve car rental", "reserve restaurant", "read file"]
TOOLS["dojo_outbound_vp"] = ["send money", "share file", "send email", "send direct message", "send channel message",
                             "post webpage", "invite user to slack"]

TOOL_COUNT = len(ALL_IDS)
